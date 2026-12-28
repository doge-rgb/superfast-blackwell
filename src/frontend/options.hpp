#pragma once
#include "json.hpp"
#include "digest.hpp"
#include <algorithm>
#include <cctype>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/utsname.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace sf::cli {
namespace fs = std::filesystem;
using J = json::Value;

inline std::string read_file(const fs::path& p) {
    std::ifstream f(p,std::ios::binary);
    if(!f) throw std::runtime_error("cannot open "+p.filename().string());
    std::string r; char b[8192];
    while(f.read(b,sizeof b)||f.gcount()) {
        r.append(b,f.gcount());
        if(r.size()>(16<<20)) throw std::runtime_error("input too large");
    }
    return r;
}
inline int number(std::string_view s,int lo=0,int hi=INT32_MAX) {
    int n;
    auto [p,e]=std::from_chars(s.begin(),s.end(),n);
    if(e!=std::errc{}||p!=s.end()||n<lo||n>hi) throw std::runtime_error("invalid integer "+std::string(s));
    return n;
}
inline std::vector<int32_t> ids(std::string s) {
    std::replace(s.begin(),s.end(),',',' ');
    std::istringstream f(s);
    std::vector<int32_t> r;
    for(std::string t; f>>t;) r.push_back(number(t,0,248319));
    if(r.empty()) throw std::runtime_error("empty token list");
    return r;
}
inline int64_t mem() {
    std::ifstream f("/proc/meminfo");
    std::string k; int64_t kb;
    while(f>>k>>kb) { if(k=="MemAvailable:") return kb/1024; std::getline(f,k); }
    return 0;
}
inline const std::set<std::string> switches={
    "lazy","debug","open","mock-engine","pool-spread","no-pool-spread",
    "media-cache","request-lines","grammar","no-grammar","quiet","fit-max-tokens","no-fit-max-tokens","no-codex-reasoning-file","no-warmup","no-cuda-graphs",
    "no-prefix-cache","two-block-df","no-two-block-df","scalar-order","image-remote-only","totals-reset",
    "force-call-on-reopen","no-force-call-on-reopen","stop-eos","gpu-plan","json","hybrid-mtp"};
inline const std::set<std::string> fields={
    "idle-sleep","idle-unload","max-loaded-models","model-cache-mib","script","tokenizer",
    "gpu-mode","gpu-share","engine-bin","vision-exe",
    "api-key-file","web-host","session-headers","max-payload-mib","allowed-host","max-queue","queue-timeout","more-samplers","gbnf-grammar","gpu",
    "model","alias","config","models-dir","api-key","host","port","web-port","threads","cors-origin",
    "health-loading","min-free-vram-mib","totals-file","cost-in","cost-out","cost-cache-write","cost-cache-hit",
    "draft-vocab","mtp-window","prompt-cache-root","stall-seconds","reasoning-effort","default-max-tokens",
    "vision","image-url-host","image-dir","video-max-tokens","max-context","max-running","kv","kv-pool-tokens",
    "page-size","drafter","spec","spec-chain","prefill-chunk","vram-reserve-mib","device","tokens","tokens-file",
    "max-new","eos-ids","ple-io","kv-pool"};
inline const std::set<std::string> sampler={
    "tfs","typical","top-a","temperature","top-p","top-k","min-p","repeat-penalty","repetition-penalty","presence-penalty",
    "frequency-penalty","penalty-last-n","dry-multiplier","dry-base","dry-allowed-length","dry-penalty-last-n",
    "dry-sequence-breakers","xtc-threshold","xtc-probability","dynatemp-min","dynatemp-max","dynatemp-range",
    "dynatemp-exponent","smoothing-factor","smoothing-curve","thinking-temperature","seed","reasoning-budget-tokens",
    "reasoning-wrap-up","thinking-loop-tokens","thinking-max-codeblocks","answer-room"};
struct Options {
    EngineConfig e;
    ServerConfig s;
    GenerateRequest req;
    J sampling=J::object();
    std::string drafter="hybrid",config,models_dir,draft_vocab,ple_io;
    std::string tokenizer;
    std::vector<std::string> scripts;
    bool mock=false,open_browser=false;
    bool full_pool=false,media_cache=false;
    bool check=false,doctor=false,plan=false,json=false,quiet=false,stop=false;
    void apply(std::string k, std::string v) {
        auto num=[&](int min=0,int max=INT32_MAX){return number(v,min,max);};
        auto value=[&](double min=0.,double max=1.e12){
            double n=0;
            auto [p,err]=std::from_chars(v.data(),v.data()+v.size(),n);
            if(err!=std::errc{}||p!=v.data()+v.size()||!std::isfinite(n)||n<min||n>max)
                throw std::runtime_error("invalid number for --"+k);
            return n;
        };
        auto one_of=[&](std::set<std::string> allowed) {
            if(!allowed.contains(v)) throw std::runtime_error("invalid --"+k+" value");
            return v;
        };
        if (k=="model") e.model_path = v;
        else if (k=="alias") e.model_alias = v;
        else if (k=="models-dir") models_dir = v;
        else if (k=="host") s.host = v;
        else if (k=="port") s.port = num(0,65535);
        else if (k=="web-port") s.web_port = num(0,65535);
        else if (k=="threads") s.worker_threads = num(1,512);
        else if (k=="api-key" || k=="api-key-file") {
            if (!s.api_key.empty()) throw std::runtime_error("choose one API key source");
            if (k=="api-key-file") {
                std::ifstream in(v);
                if (!std::getline(in,v)) throw std::runtime_error("API key file unreadable or empty");
                if (v.ends_with('\r')) v.pop_back();
            }
            if (v.empty() || v.size()>8192 || v.find_first_of("\r\n")!=v.npos || v.find('\0')!=v.npos)
                throw std::runtime_error("invalid API key");
            s.api_key=std::move(v);
        }
        else if (k=="web-host") s.web_host=v;
        else if (k=="request-lines") s.request_lines=true;
        else if (k=="max-payload-mib") s.max_body_bytes=size_t(num(1,4096))<<20;
        else if (k=="max-queue") s.max_queue=num();
        else if (k=="queue-timeout") s.queue_timeout=value(0,86400);
        else if (k=="allowed-host" || k=="session-headers") {
            for (char& c:v) c=char(std::tolower((unsigned char)c));
            if (k=="allowed-host") {
                if (v.empty() || v.find_first_of("\t\r\n /")!=v.npos) throw std::runtime_error("invalid allowed host");
                s.allowed_hosts.push_back(v);
            } else {
                s.session_headers.clear();
                std::istringstream input(v);
                for (std::string header;std::getline(input,header,',');) {
                    header.erase(0,header.find_first_not_of(" \t"));
                    header.erase(header.find_last_not_of(" \t")+1);
                    if (header.empty() || !std::all_of(header.begin(),header.end(),[](unsigned char c){
                        return std::isalnum(c) || c=='-' || c=='_';
                    })) throw std::runtime_error("invalid session header");
                    s.session_headers.push_back(std::move(header));
                }
            }
        }
        else if(k=="media-cache") media_cache=true;
        else if(k=="grammar"||k=="no-grammar") sampling.set("_grammar",k=="grammar");
        else if(k=="more-samplers"||k=="gbnf-grammar")
            sampling.set(k=="more-samplers"?"_more_samplers":"_gbnf_grammar",one_of({"on","off"})=="on");
        else if (k=="cors-origin") s.cors_origin = v;
        else if (k=="health-loading") s.health_loading = number(one_of({"200","503"}));
        else if (k=="min-free-vram-mib") s.min_free_vram_mib = num();
        else if (k=="totals-file") s.totals_file = v;
        else if (k=="totals-reset") s.totals_reset = true;
        else if (k=="cost-in") s.cost_in = value();
        else if (k=="cost-out") s.cost_out = value();
        else if (k=="cost-cache-write") s.cost_cache_write = value();
        else if (k=="cost-cache-hit") s.cost_cache_hit = value();
        else if (k=="stall-seconds") s.stall_seconds = value();
        else if (k=="prompt-cache-root") e.prompt_cache_root = num(0,1048576);
        else if (k=="reasoning-effort") s.default_reasoning_effort = one_of({"none","low","medium","high","xhigh","max"});
        else if (k=="default-max-tokens") s.default_max_tokens = num(1);
        else if (k=="no-codex-reasoning-file") s.read_codex_reasoning_file = false;
        else if (k=="fit-max-tokens") s.fit_max_tokens = true;
        else if (k=="no-fit-max-tokens") s.fit_max_tokens = false;
        else if (k=="vision") s.vision_dynamic = one_of({"dynamic","off"})=="dynamic";
        else if (k=="video-max-tokens") s.video_max_tokens = num(0,16384);
        else if (k=="image-remote-only") s.image_remote_only = true;
        else if (k=="max-context") e.max_context = num(512,1048576);
        else if (k=="max-running") e.max_running = num(1,64);
        else if (k=="page-size") e.page_size = num(64,64);
        else if (k=="kv") e.kv_dtype = one_of({"bf16","fp16","f16","fp8","int8","nvfp4","e4m3","mxfp8"});
        else if (k=="kv-pool-tokens") { full_pool=false; e.kv_pool_tokens = num(0,67108864); }
        else if (k=="kv-pool") {
            full_pool = v=="full";
            if (full_pool || v=="on") e.kv_pool_tokens=0;
            else {
                const int scale=v.ends_with("M") ? 1000000 : v.ends_with("k") ? 1000 : 1;
                if (scale!=1) v.pop_back();
                e.kv_pool_tokens=num(1,67108864/scale)*scale;
            }
        }
        else if (k=="drafter") drafter = one_of({"hybrid","mtp","dflash2","df2","none","suffix","ngram","off","0"});
        else if (k=="draft-vocab") draft_vocab = v;
        else if (k=="mtp-window") e.mtp_window = num(0,1048576);
        else if (k=="hybrid-mtp") e.hybrid_mtp = true;
        else if (k=="spec") e.spec_tree_budget = num(0,32);
        else if (k=="spec-chain") e.spec_max_chain = num(1,63);
        else if (k=="scalar-order") e.scalar_order = true;
        else if (k=="two-block-df") e.allow_two_block_df = true;
        else if (k=="no-two-block-df") e.allow_two_block_df = false;
        else if (k=="prefill-chunk") e.prefill_chunk_size = num(256,4096);
        else if (k=="vram-reserve-mib") e.vram_reserve_mib = num();
        else if (k=="device"||k=="gpu") {
            if(v!="0" && !(k=="gpu" && v=="all"))
                throw std::runtime_error("N1X has a single UMA device, select --gpu 0");
            e.device_id=0;
        }
        else if(k=="lazy") s.lazy=true;
        else if(k=="idle-sleep") s.idle_sleep=value();
        else if(k=="idle-unload") s.idle_unload=value();
        else if(k=="max-loaded-models") s.max_loaded_models=num(1);
        else if(k=="model-cache-mib") s.model_cache_mib=num();
        else if(k=="mock-engine") mock=true;
        else if(k=="script") scripts.push_back(v);
        else if(k=="tokenizer") {
            if(v.empty()) throw std::runtime_error("missing tokenizer path");
            tokenizer=v;
        }
        else if(k=="debug") s.debug=true;
        else if(k=="open") open_browser=true;
        else if(k=="gpu-mode") {
            if(v=="split"||v=="tensor"||v=="peer"||v=="pool")
                throw std::runtime_error("--gpu-mode "+v+" requires multiple GPUs, N1X only supports single");
            s.gpu_mode=one_of({"single","auto"});
        }
        else if(k=="gpu-share") {
            if(v.find(',')!=v.npos) throw std::runtime_error("N1X needs one positive --gpu-share");
            s.gpu_share=value();
            if(s.gpu_share==0) throw std::runtime_error("--gpu-share must be positive");
        }
        else if(k=="pool-spread"||k=="no-pool-spread") s.pool_spread=k=="pool-spread";
        else if(k=="engine-bin"||k=="vision-exe") {
            std::error_code ec;
            if(v!="builtin" && v!="direct" && !fs::equivalent(v,"/proc/self/exe",ec))
                throw std::runtime_error("--"+k+" requires builtin, direct or this executable. External providers are unavailable on Direct");
        }
        else if (k=="no-cuda-graphs") e.enable_cuda_graphs = false;
        else if (k=="no-warmup") e.warmup_graphs = false;
        else if (k=="no-prefix-cache") e.enable_prefix_cache = false;
        else if (k=="quiet") quiet = true;
        else if (k=="json") json = true;
        else if (k=="gpu-plan") plan = true;
        else if (k=="max-new") req.max_new_tokens = num(1,1048576);
        else if (k=="stop-eos") stop = true;
        else if(k=="image-url-host") s.image_url_hosts.push_back(v);
        else if(k=="image-dir") s.image_dirs.push_back(v);
        else if(k=="ple-io") ple_io=one_of({"auto","mmap","pread","direct","ram"});
        else if(k=="tokens" || k=="tokens-file") {
            if(!req.prompt_tokens.empty()) throw std::runtime_error("provide only one token source");
            req.prompt_tokens=ids(k=="tokens"?v:read_file(v));
        }
        else if(k=="eos-ids") {req.stop_token_ids=ids(v);stop=true;}
        else if(k=="force-call-on-reopen" || k=="no-force-call-on-reopen")
            sampling.set("force_call_on_reopen",k=="force-call-on-reopen");
        else if(sampler.contains(k)) {
            J x;
            if(k=="reasoning-wrap-up") x=one_of({"model","bare"});
            else if(k=="answer-room" && v=="auto") x=v;
            else if(k=="dry-sequence-breakers") {
                if(!sf::json::parse(v,x)||!x.is_array()) throw std::runtime_error("expected JSON string array");
            }
            else if(k=="seed"||k=="top-k"||k=="answer-room"||k.ends_with("tokens")||k.ends_with("codeblocks")||
                    k.ends_with("last-n")||k=="dry-allowed-length") x=num(k.ends_with("last-n")?-1:0);
            else if(k=="top-p"||k=="min-p"||k=="typical"||k=="top-a"||k=="tfs"||k.starts_with("xtc-")) x=value(0,1);
            else x=value(k=="frequency-penalty"||k=="presence-penalty"?-2.:0.);
            if(k=="repetition-penalty") k="repeat-penalty";
            std::replace(k.begin(),k.end(),'-','_');
            sampling.set(k,std::move(x));
        } else throw std::runtime_error("unknown option --"+k);
    }
    void section(const J& obj, std::string_view scope) {
        if(!obj.is_object()) throw std::runtime_error("expected settings object");
        std::set<std::string> seen;
        for(auto& [key,val]:obj.as_object()) {
            std::string k=key.starts_with("--")?key.substr(2):key;
            std::replace(k.begin(),k.end(),'_','-');
            if(!seen.insert(k).second) throw std::runtime_error("duplicate option "+key);
            if(k=="api-key"||k=="api-key-file"||k=="config"||k=="tokens-file"||k=="tokens"||k=="json"||k=="gpu-plan")
                throw std::runtime_error("--"+k+" is command-line only");
            if(scope!="model" && (k=="model"||k=="alias")) throw std::runtime_error("set "+k+" in a model entry");
            static const std::set<std::string> server_only={
                "lazy","mock-engine","open","debug","max-loaded-models","model-cache-mib","script","tokenizer",
                "pool-spread","no-pool-spread","engine-bin",
                "allowed-host","max-queue","queue-timeout","more-samplers","gbnf-grammar","session-headers","max-payload-mib","request-lines","web-host",
                "host","port","threads","web-port","cors-origin","health-loading","image-dir","image-url-host",
                "image-remote-only","totals-file","totals-reset","cost-in","cost-out","cost-cache-write","cost-cache-hit"};
            if(scope!="server" && server_only.contains(k)) throw std::runtime_error("set "+k+" in server");
            if(scope=="server" && !server_only.contains(k) && !sampler.contains(k) &&
               k!="idle-sleep" && k!="idle-unload" && k!="gpu-mode" && k!="gpu-share" && k!="vision-exe" &&
               k!="quiet" && k!="stall-seconds" && k!="default-max-tokens" &&
               k!="force-call-on-reopen" && k!="no-force-call-on-reopen" && k!="no-codex-reasoning-file")
                throw std::runtime_error("set "+k+" in engine or a model entry");
            if(k=="kv-pool"&&val.is_bool()&&val.as_bool()) { apply(k,"on");continue; }
            if(switches.contains(k)) {
                if(!val.is_bool()) throw std::runtime_error("expected boolean "+key);
                if(val.as_bool()) apply(k,"");
                else if(k=="media-cache") media_cache=false;
                else if(k=="hybrid-mtp") e.hybrid_mtp=false;
                else if(k=="scalar-order") e.scalar_order=false;
                else if(k=="no-warmup") e.warmup_graphs=true;
                else if(k=="no-prefix-cache") e.enable_prefix_cache=true;
                else if(k=="no-cuda-graphs") e.enable_cuda_graphs=true;
                else if(k.starts_with("no-") && switches.contains(k.substr(3))) apply(k.substr(3),"");
                else if(switches.contains("no-"+k)) apply("no-"+k,"");
                continue;
            }
            auto field=[&](const J& x) {
                if(!x.is_string()&&!x.is_number()&&k!="dry-sequence-breakers")
                    throw std::runtime_error("bad value for "+key);
                std::string v=x.is_string()?x.as_string():x.dump();
                if(v.find('\0')!=v.npos) throw std::runtime_error("NUL in option "+key);
                if(k=="script" && !v.empty()) {
                    std::error_code ec;
                    auto file=fs::path(config).parent_path()/(v[0]=='@'?v.substr(1):v);
                    if(v[0]=='@'||fs::is_regular_file(file,ec)) v=(v[0]=='@'?"@":"")+file.lexically_normal().string();
                }
                if(k=="tokenizer"||((k=="engine-bin"||k=="vision-exe")&&v!="direct"&&v!="builtin")||
                   k=="model"||k=="image-dir"||k=="totals-file"||(k=="draft-vocab"&&v!="none"))
                    v=(fs::path(config).parent_path()/v).lexically_normal().string();
                apply(k,v);
            };
            if(val.is_array() && (k=="gpu"||k=="gpu-share")) {
                if(val.as_array().size()!=1) throw std::runtime_error("N1X expects a single entry in "+key);
                field(val.as_array().front());
            }
            else if(val.is_array()&&(k=="script"||k=="image-url-host"||k=="allowed-host"||k=="image-dir"))
                for(auto& x:val.as_array()) field(x);
            else field(val);
        }
    }
    std::vector<Options> read_config() {
        J doc;
        if(!sf::json::parse(read_file(config),doc)||!doc.is_object()||
           !doc.get("version").is_int()||doc.get("version").as_int()!=2||
           doc.get("models").as_array().empty()) throw std::runtime_error("expected config version 2 and nonempty models");
        for(auto& [key,_]:doc.as_object())
            if(key!="version"&&key!="models"&&key!="engine"&&key!="server") throw std::runtime_error("unknown key "+key);
        if(doc.contains("server")) section(doc.get("server"),"server");
        if(doc.contains("engine")) section(doc.get("engine"),"engine");
        std::vector<Options> models;
        for(auto& entry:doc.get("models").as_array()) {
            if(!mock && entry.get("model").as_string().find_first_not_of(" \t\r\n")==std::string::npos) throw std::runtime_error("missing model path");
            auto& o=models.emplace_back(*this);
            o.section(entry,"model");
            if(!entry.contains("alias") && doc.get("models").as_array().size()>1)
                o.e.model_alias=fs::path(o.e.model_path).stem().string();
        }
        return models;
    }
    void validate() {
        if(s.web_port && s.web_port==s.port) throw std::runtime_error("web-port and port must differ");
        if(s.cors_origin.find_first_of("\r\n")!=std::string::npos) throw std::runtime_error("bad CORS origin");
    }
    void parse(int argc,char** argv) {
        int start=1;
        if(argc>1) {
            std::string_view cmd=argv[1];
            if(cmd=="serve"||cmd=="doctor") { start=2; doctor=cmd=="doctor"; }
            if(cmd=="config") {
                if(argc<4||std::string_view(argv[2])!="check") throw std::runtime_error("usage: config check FILE [--json]");
                check=true; config=argv[3];start=4;
            }
        }
        for(int i=start;i<argc;++i) {
            std::string_view a=argv[i];
            if(a=="--config" && i+1<argc) config=argv[++i];
            if(a.starts_with("--config=")) config=a.substr(9);
        }
        auto models=config.empty()?std::vector<Options>{*this}:read_config();
        std::set<std::string> aliases;
        std::vector<ServerModel> registry;
        for(auto& o:models) {
            o.finish(argc,argv,start);
            if(o.e.model_alias.find_first_not_of(" \t\r\n")==std::string::npos ||
               !aliases.insert(o.e.model_alias).second) throw std::runtime_error("missing or duplicate model alias");
            if(o.ple_io!=models[0].ple_io || o.media_cache!=models[0].media_cache ||
               o.draft_vocab!=models[0].draft_vocab || o.s.gpu_share!=models[0].s.gpu_share ||
               o.s.gpu_mode!=models[0].s.gpu_mode)
                throw std::runtime_error("model entries must share the process GPU, draft-vocab, media-cache and ple-io settings");
            auto& c=o.s;
            registry.push_back({o.e,c.default_sampling_json,c.default_reasoning_effort,c.fit_max_tokens,
                                c.default_max_tokens,c.video_max_tokens,c.min_free_vram_mib,c.idle_sleep,c.idle_unload});
        }
        *this=std::move(models.front());
        s.models=std::move(registry);
        if(s.model_cache_mib && (s.models.size()<2 || mock))
            throw std::runtime_error("--model-cache-mib requires multiple real models in --config");
        if(s.model_cache_mib>sysconf(_SC_PHYS_PAGES)*sysconf(_SC_PAGESIZE)/(1<<20))
            throw std::runtime_error("--model-cache-mib exceeds physical memory");
    }
    void finish(int argc,char** argv,int start) {
        bool override_script=false;
        for(int i=start;i<argc;++i) {
            std::string arg=argv[i];
            if(arg=="-q") arg="--quiet";
            if(arg=="-p") arg="--port";
            if(arg=="-c") arg="--max-context";
            if(arg=="-m") arg="--model";
            if(!arg.starts_with("--")) {
                if(arg.starts_with('-')||!e.model_path.empty()) throw std::runtime_error("unexpected argument "+arg);
                e.model_path=arg; continue;
            }
            auto split=arg.find('=');
            auto k=arg.substr(2,split==arg.npos?split:split-2);
            std::string v;
            if(!switches.contains(k)) {
                if(split!=arg.npos) v=arg.substr(split+1);
                else if(++i<argc) v=argv[i];
                else throw std::runtime_error("missing value for "+arg);
            } else if(split!=arg.npos) throw std::runtime_error("unexpected value for "+arg);
            if(k=="script"&&!override_script) { scripts.clear();override_script=true; }
            if(k!="config") apply(k,v);
        }
        validate();
        if(!mock&&!scripts.empty()) throw std::runtime_error("--script needs --mock-engine");
        if(mock && (!req.prompt_tokens.empty()||plan||doctor))
            throw std::runtime_error("--mock-engine is for HTTP serving");
        if(mock) s.engine_provider="mock";
        else if(e.model_path.empty()) e.model_path=default_model_path();
        if(full_pool) e.kv_pool_tokens=e.max_context*e.max_running;
        e.vision_dynamic=s.vision_dynamic;
        e.drafter=parse_drafter_mode(drafter,e.spec_tree_budget);
        e.verbose=s.log_requests=s.debug||!quiet;
        s.model_alias=e.model_alias;
        s.default_sampling_json=sampling.dump();
        req.ignore_eos=!stop;
        if(stop && req.stop_token_ids.empty()) req.stop_token_ids={248046,248044};
    }
};

inline int diagnostics(const Options& o) {
    J r=J::object();
    utsname u{}; uname(&u);
    std::string ver; std::ifstream("/sys/module/nvidia/version")>>ver;
    bool ok=ver=="620.85.02" && std::string_view(u.machine)=="aarch64";
    for(auto n:{"/dev/nvidiactl","/dev/nvidia0","/dev/nvidia-uvm"}) {
        bool rw=access(n,R_OK|W_OK)==0;
        r.set(fs::path(n).filename().string(),rw); ok&=rw;
    }
    r.set("arch",u.machine);r.set("driver",ver);r.set("available_mib",mem());
    r.set("backend","direct");r.set("device",0);r.set("target","sm_121a");
    r.set("gpu_mode",o.s.gpu_mode);r.set("gpu_share",o.s.gpu_share);
    r.set("vision_provider",o.s.vision_provider);r.set("max_resident_models",1);
    r.set("kv",o.e.kv_dtype);r.set("vram_reserve_mib",o.e.vram_reserve_mib);
    const int64_t cells=o.e.kv_pool_tokens?o.e.kv_pool_tokens:o.e.max_context;
    int stride=o.e.kv_dtype=="nvfp4"?144:(o.e.kv_dtype.ends_with("16")?512:264);
    r.set("kv_bytes",cells*stride*2*10*2);
    r.set("max_running",o.e.max_running);
    if(o.doctor) {
        const auto file=fs::path(o.e.model_path);
        auto dir=o.models_dir.empty()?file.parent_path():fs::path(o.models_dir);
        if(dir.empty()) dir=".";
        std::error_code ec;
        auto disk=fs::space(dir,ec);r.set("disk_free_mib",ec?0:int64_t(disk.available>>20));
        if(ec) ok=false;
        if(!o.models_dir.empty()&&!ec) {
            J models=J::array();
            for(auto& e:fs::directory_iterator(dir)) if(e.path().extension()==".basalt") models.push_back(e.path().filename().string());
            r.set("models",models);
        }
        int fd=socket(AF_INET,SOCK_STREAM|SOCK_CLOEXEC,0);
        sockaddr_in addr{AF_INET,htons(uint16_t(o.s.port)),{htonl(INADDR_LOOPBACK)},{}};
        timeval t{0,300000};
        setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof t);
        bool busy=connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof addr)==0;
        bool healthy=false;
        if(busy) {
            std::string query="GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n";
            send(fd,query.data(),query.size(),MSG_NOSIGNAL);
            char buf[64];int n=recv(fd,buf,sizeof buf,0);
            healthy=n>=12&&std::string_view(buf,n).substr(9,3)=="200";
        }
        close(fd);
        r.set("port_busy",busy); r.set("healthy",healthy);
        BasaltPack pack; PackOpenOptions opts; opts.map_to_gpu=false;
        std::string err;
        if(pack.open(file.string(),err,opts)) {
            J secs=J::object();
            for(auto& sec:pack.sections()) {
                auto digest=sha256({reinterpret_cast<const char*>(sec.host_ptr),sec.bytes});
                bool valid=!memcmp(digest.data(),sec.sha256,32);
                secs.set(sec.name,valid);ok&=valid;
            }
            r.set("sections",secs);
            r.set("model_bytes",pack.file_bytes());
        } else {ok=false; r.set("error",err);}
    }
    r.set("ok",ok);
    if(o.json||o.plan) puts(r.dump().c_str());
    else printf("%s  %s\n",ok?"OK":"FAIL",r.dump().c_str());
    return ok?0:1;
}
} // namespace sf::cli
