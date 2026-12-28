#pragma once
#include "http_api.hpp"
#include "sf_server.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <unistd.h>

namespace sf::api {

struct Histogram {
    static constexpr double edges[]{.001,.002,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,60,120,300,600};
    std::array<uint64_t,std::size(edges)> buckets{};
    uint64_t count = 0;
    double sum = 0;
    void add(double ms) {
        const double seconds = std::max(0.,ms*0.001);
        ++count;
        sum += seconds;
        for (size_t i=0;i<buckets.size();++i) buckets[i] += seconds <= edges[i];
    }
    void print(std::ostream& out, std::string_view name, const std::string& labels) const {
        out << "# TYPE " << name << " histogram\n";
        for (size_t i=0;i<buckets.size();++i)
            out << name << "_bucket{" << labels << ",le=\"" << edges[i] << "\"} " << buckets[i] << '\n';
        out << name << "_bucket{" << labels << ",le=\"+Inf\"} " << count << '\n'
            << name << "_count{" << labels << "} " << count << '\n'
            << name << "_sum{" << labels << "} " << sum << '\n';
    }
};

class Telemetry {
    struct Counts {
        uint64_t requests=0, prompt=0, reused=0, written=0;
        double prompt_ms=0, decode_ms=0;
        int64_t since=std::time(nullptr);
    } counts;
    std::mutex mu;
    std::string file;
    static constexpr const char* prices[]{"cost_input_per_million","cost_output_per_million",
                                          "cost_cache_write_per_million","cost_cache_hit_per_million"};
    std::array<double,4> cost{};
    uint64_t peak_live=0,peak_wait=0,peak_kv=0,errors=0;
    Histogram ttft, duration, tpot, queue;
    std::unordered_map<std::string,uint64_t> finishes;
    J totals_locked() const {
        const auto& c=counts;
        auto out=object({{"requests",c.requests},{"prompt",c.prompt},{"reused",c.reused},{"written",c.written},
                         {"since",c.since},{"prompt_ms",c.prompt_ms},{"decode_ms",c.decode_ms},
                         {"prompt_tokens",c.prompt},{"completion_tokens",c.written}});
        auto rate = [&](int i){return cost[i] < 0 ? cost[0] : cost[i];};
        for (int i=0;i<4;++i) out.set(prices[i],rate(i));
        const uint64_t reused=std::min(c.prompt,c.reused);
        out.set("cost_usd",((c.prompt-reused)*rate(2)+reused*rate(3)+c.written*rate(1))/1e6);
        out.set("write_errors",errors);
        return out;
    }
    bool save() {
        if (file.empty()) return true;
        auto bytes=totals_locked().dump()+"\n";
        auto path=file+".XXXXXX";
        int fd=::mkstemp(path.data());
        if (fd<0) { ++errors; return false; }
        size_t offset=0;
        while(offset<bytes.size()) {
            ssize_t n=::write(fd, bytes.data()+offset, bytes.size()-offset);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) break;
            offset+=size_t(n);
        }
        if (::close(fd)!=0 || offset!=bytes.size() || ::rename(path.c_str(),file.c_str())!=0) {
            ::unlink(path.c_str());
            ++errors;
            return false;
        }
        return true;
    }
    void observe_locked(const EngineStats& st, int live) {
        int running=std::max(st.active_decode_slots,std::min(live,st.max_running));
        peak_live=std::max(peak_live,uint64_t(running));
        peak_wait=std::max(peak_wait,uint64_t(std::max(0,live-running)));
        peak_kv=std::max(peak_kv,uint64_t(std::max<int64_t>(0,st.kv_used_tokens)));
    }
public:
    explicit Telemetry(const ServerConfig& cfg)
        :file(cfg.totals_file),cost{cfg.cost_in,cfg.cost_out,cfg.cost_cache_write,cfg.cost_cache_hit} {
        if(file=="off"||file=="none") file.clear();
        if(file.empty()) return;
        if(cfg.totals_reset) {reset(); return;}
        std::ifstream stream(file);
        std::string bytes((std::istreambuf_iterator<char>(stream)),{});
        J saved;
        if(bytes.size()>65536 || !json::parse(bytes,saved) || !saved.is_object()) return;
        auto get = [&](const char* key){return std::max<int64_t>(0,saved.get(key).is_int()?saved.get(key).as_int():0);};
        counts.requests=get("requests");
        counts.prompt=get("prompt");
        counts.reused=get("reused");
        counts.written=get("written");
        counts.prompt_ms=std::max(0.,saved.get("prompt_ms").as_double());
        counts.decode_ms=std::max(0.,saved.get("decode_ms").as_double());
        if(get("since")>0) counts.since=std::min(counts.since,get("since"));
    }
    J reset() {
        std::lock_guard lock(mu);
        J prev;
        if (!file.empty()) {
            auto path=std::filesystem::path(file).replace_extension(".prev.json");
            if(::rename(file.c_str(),path.c_str())==0) prev=path.filename().string();
            else if(errno!=ENOENT) return object({{"error","Cannot rotate totals"}});
        }
        counts=Counts{};
        if (!save()) return object({{"error","Cannot persist totals"}});
        return object({{"status","reset"},{"previous",prev}});
    }
    J pricing(const J& body) {
        std::lock_guard lock(mu);
        auto update=cost;
        bool any=false;
        for(int i=0;i<4;++i) {
            auto v=body.find(prices[i]);
            if(!v) continue;
            if(!v->is_null() && (!v->is_number() || !(v->as_double()>=0 && v->as_double()<=1e12)))
                return object({{"error","Prices must be nonnegative finite numbers or null"}});
            any=true;
            update[i]=v->as_double(i<2?0:-1);
        }
        if(!any) return object({{"error","No price specified"}});
        std::swap(cost,update);
        if(!save()) { cost=update; return object({{"error","Cannot persist totals"}}); }
        return object({{"status","updated"},{"totals",totals_locked()}});
    }
    J totals() {std::lock_guard lock(mu); return totals_locked();}
    J peaks(const EngineStats& st,int live) {
        std::lock_guard lock(mu);
        observe_locked(st,live);
        return object({{"running",peak_live},{"waiting",peak_wait},{"kv_used_tokens",peak_kv}});
    }
    void finish(const GenerateResult& r, std::string_view reason, double elapsed, double first) {
        std::lock_guard lock(mu);
        ++counts.requests;
        counts.prompt += r.prompt_tokens;
        counts.reused += r.cached_prefix_tokens;
        counts.written += r.generated_tokens;
        counts.prompt_ms += r.prefill_ms;
        counts.decode_ms += r.decode_ms;
        ++finishes[std::string(reason)];
        if (first>0) ttft.add(first);
        duration.add(elapsed);
        if (r.generated_tokens>1) tpot.add(r.decode_ms/(r.generated_tokens-1));
        queue.add(r.queue_wait_ms);
        save();
    }
    std::string prometheus(const EngineStats& st,int live) {
        std::lock_guard lock(mu);
        observe_locked(st,live);
        std::ostringstream out;
        std::string labels="model_name="+J(st.model_alias).dump();
        auto add=[&](std::string_view name,auto value,std::string_view kind="gauge",std::string extra=""){
            out<<"# TYPE basalt_"<<name<<' '<<kind<<"\nbasalt_"<<name<<'{'<<labels<<extra<<"} "<<value<<'\n';
        };
        add("requests_running",std::min(live,st.max_running));
        add("requests_waiting",std::max(0,live-st.max_running));
        add("requests_running_peak",peak_live);
        add("requests_waiting_peak",peak_wait);
        add("kv_cache_used_tokens_peak",peak_kv);
        add("kv_cache_used_tokens",st.kv_used_tokens);
        add("kv_cache_capacity_tokens",st.kv_capacity_tokens);
        add("kv_cache_usage_ratio",double(st.kv_used_tokens)/std::max<int64_t>(1,st.kv_capacity_tokens));
        add("prompt_tokens_total",counts.prompt,"counter");
        add("generation_tokens_total",counts.written,"counter");
        add("prefix_cache_hit_tokens_total",counts.reused,"counter");
        add("prefix_cache_query_tokens_total",counts.prompt,"counter");
        add("draft_tokens_total",st.total_draft_offered,"counter");
        add("draft_tokens_accepted_total",st.total_draft_accepted,"counter");
        add("prompt_seconds_total",counts.prompt_ms*.001,"counter");
        add("decode_seconds_total",counts.decode_ms*.001,"counter");
        add("max_context_tokens",st.max_context);
        add("decode_tokens_per_second",st.live_decode_tok_s);
        add("prefill_tokens_per_second",st.last_prefill_tok_s);
        add("model_state",1,"gauge",st.loaded?",state=\"loaded\"":",state=\"unloaded\"");
        out<<"# TYPE basalt_requests_finished_total counter\n";
        for (auto& [k,n]: finishes)
            out<<"basalt_requests_finished_total{"<<labels<<",finish_reason="<<J(k).dump()<<"} "<<n<<'\n';
        ttft.print(out,"basalt_time_to_first_token_seconds",labels);
        duration.print(out,"basalt_request_duration_seconds",labels);
        tpot.print(out,"basalt_time_per_output_token_seconds",labels);
        queue.print(out,"basalt_request_queue_time_seconds",labels);
        return out.str();
    }
};
} // namespace sf::api
