#pragma once

#include "sf_engine.hpp"
#include "grammar.hpp"
#include <memory>

namespace sf::sampling {
using json::Value;
using grammar::require;
using Tokens=std::span<const int32_t>;

// Extract sampling parameters cleanly from OpenAI / Basalt / vLLM JSON fields
inline SamplingParams parse_sampling_params(const json::Value& req, bool is_chat) {
    SamplingParams sp{};
    const json::Value* t_val = req.find("temperature");
    if (t_val && t_val->is_number()) {
        sp.temperature = static_cast<float>(std::max(0.0, t_val->as_double(0.0)));
    } else {
        // Qwen4 default chat sampling when omitted; raw completions default 0.0
        sp.temperature = is_chat ? 0.6f : 0.0f;
    }

    if (sp.temperature <= 1e-6f && req.get("thinking_temperature").as_double()<=0 && req.get("dynatemp_max").as_double()<=0) {
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.min_p = 0.0f;
    } else {
        const json::Value* tp = req.find("top_p");
        sp.top_p = (tp && tp->is_number()) ? static_cast<float>(std::clamp(tp->as_double(0.95), 1e-4, 1.0))
                                           : (is_chat ? 0.95f : 1.0f);
        const json::Value* tk = req.find("top_k");
        sp.top_k = (tk && tk->is_number()) ? static_cast<int32_t>(std::max<int64_t>(0, tk->as_int(0)))
                                           : (is_chat ? 20 : 0);
        const json::Value* mp = req.find("min_p");
        sp.min_p = (mp && mp->is_number()) ? static_cast<float>(std::clamp(mp->as_double(0.0), 0.0, 1.0)) : 0.0f;
    }

    if (const json::Value* seed_v = req.find("seed"); seed_v && seed_v->is_number()) {
        sp.seed = static_cast<uint64_t>(seed_v->as_int(0));
        sp.has_seed = true;
    }
    if (const json::Value* rp = req.find("repetition_penalty"); rp && rp->is_number()) {
        sp.repetition_penalty = static_cast<float>(std::max(0.01, rp->as_double(1.0)));
    }
    if (const json::Value* fp = req.find("frequency_penalty"); fp && fp->is_number()) {
        sp.frequency_penalty = static_cast<float>(fp->as_double(0.0));
    }
    if (const json::Value* pp = req.find("presence_penalty"); pp && pp->is_number()) {
        sp.presence_penalty = static_cast<float>(pp->as_double(0.0));
    }
    if (const json::Value* pln = req.find("penalty_last_n"); pln && pln->is_number()) {
        sp.penalty_last_n = static_cast<int32_t>(std::max<int64_t>(0, pln->as_int(64)));
    }

    // Logprobs: chat uses bool `logprobs` + int `top_logprobs`; raw completions uses int `logprobs`
    if (const json::Value* lp = req.find("logprobs")) {
        if (lp->is_bool() && lp->as_bool()) {
            int32_t top_lp = 0;
            if (const json::Value* tlp = req.find("top_logprobs"); tlp && tlp->is_number()) {
                top_lp = static_cast<int32_t>(std::clamp<int64_t>(tlp->as_int(0), 0, 20));
            }
            sp.logprobs = top_lp;
        } else if (lp->is_number()) {
            int64_t n = lp->as_int(-1);
            sp.logprobs = (n >= 0) ? static_cast<int32_t>(std::min<int64_t>(n, 20)) : -1;
        }
    }
    return sp;
}

inline Value options(const Value& request,std::string_view defaults) {
    // Copy only sampler fields, never duplicate large histories or images.
    Value result=Value::object();
    if (!defaults.empty() && defaults!="{}")
        require(json::parse(defaults,result) && result.is_object(),"Invalid server sampling defaults");
    for (const char* k:{"temperature","seed","top_k","top_p","min_p","penalty_last_n","repeat_penalty",
              "repetition_penalty","presence_penalty","frequency_penalty","logprobs","top_logprobs","logit_bias",
              "tfs","typical","top_a","xtc_threshold","xtc_probability","dynatemp_min","dynatemp_max","dynatemp_range","dynatemp_exponent",
              "smoothing_factor","smoothing_curve","dry_multiplier","dry_base","dry_allowed_length","dry_penalty_last_n",
              "dry_sequence_breakers","thinking_temperature","thinking_loop_tokens","thinking_max_codeblocks",
              "force_call_on_reopen","reasoning_budget_tokens","reasoning_wrap_up","answer_room","thinking_budget",
              "ignore_eos","response_format","grammar","json_schema","grammar_schema","output_config","output_format","tool_choice"})
        if (auto* v=request.find(k); v && !v->is_null()) result.set(k,*v);
    if (request.get("text").contains("format")) result.set("output_format",request.get("text").get("format"));
    if (auto* v=request.find("repeat_penalty"); v && !request.contains("repetition_penalty")) result.set("repetition_penalty",*v);
    if (!result.contains("repetition_penalty") && result.contains("repeat_penalty")) {
        auto v=result.get("repeat_penalty");
        result.set("repetition_penalty",std::move(v));
    }
    return result;
}

inline const Value& format(const Value& req) {
    if (req.get("text").contains("format")) return req.get("text").get("format");
    if (req.get("output_config").contains("format")) return req.get("output_config").get("format");
    if (req.contains("output_format")) return req.get("output_format");
    return req.get("response_format");
}

inline bool hint(Value& chat,const Value& request) {
    const auto& f=format(request);
    const auto& spec=f.contains("json_schema")?f.get("json_schema"):f;
    const auto& type=f.get("type").as_string();
    if (type!="json_schema" && type!="json_object" && !request.contains("grammar")) return false;
    std::string text="Follow this output grammar exactly. Do not add commentary or Markdown. ";
    if (type=="json_schema") text+="Return JSON matching "+spec.get("schema").dump();
    else if (type=="json_object") text+="Return one JSON object.";
    else text+=request.get("grammar").as_string();
    auto* messages=chat.find_mut("messages");
    if (!messages || !messages->is_array() || messages->empty()) return false;
    auto& list=messages->as_array_mut();
    if (list[0].get("role").as_string()=="system" && list[0].get("content").is_string())
        list[0].set("content",list[0].get("content").as_string()+"\n\n"+text);
    else {
        Value sys=Value::object();
        sys.set("role","system"); sys.set("content",text);
        list.insert(list.begin(),std::move(sys));
    }
    // Small constrained outputs should not spend their whole limit reasoning.
    if (!request.contains("reasoning_effort") && !request.get("reasoning").contains("effort") &&
        !request.contains("enable_thinking") && !request.contains("thinking") &&
        !request.get("chat_template_kwargs").contains("enable_thinking")) chat.set("reasoning_effort","none");
    return true;
}

inline double number(const Value& v,const char* key,double fallback,double lo=0,double hi=1e6,bool whole=false) {
    if (const auto* p=v.find(key)) {
        const double n=p->as_double();
        if (!p->is_number() || (whole && !p->is_int()) || !std::isfinite(n) || n<lo || n>hi)
            throw std::invalid_argument(std::string("Invalid ")+key);
        return n;
    }
    return fallback;
}

struct Filter {
    const Tokenizer& tok;
    std::unique_ptr<grammar::Machine> answer,call;
    std::vector<std::pair<int,float>> bias;
    std::vector<std::string> breakers;
    bool thinking=false;
    float think_temp=-1,dry=0,base=1.75f,xtc=0,threshold=.1f,dmin=0,dmax=0,exponent=1,smoothing=0,curve=1;
    float tfs=0,typical=0,top_a=0;
    int allowed=2,window=512,k=0;
    bool narrow_filters() const { return top_a>0 || (tfs>0 && tfs<1) || (typical>0 && typical<1); }
    std::string prefix;
    explicit Filter(const Tokenizer& t):tok(t) {}

    void init(const Value& opts,const FormattedPrompt* fmt,int top_k) {
        thinking=fmt && fmt->thinking_enabled;
        if (fmt) prefix=fmt->forced_tool_open;
        if (auto* b=opts.find("logit_bias")) {
            require(b->is_object() && b->size()<=65536,"logit_bias must be a token ID map");
            std::set<int> seen;
            for (const auto& [id,v]:b->as_object()) {
                int token=-1;
                auto p=std::from_chars(id.data(),id.data()+id.size(),token);
                require(p.ec==std::errc{} && p.ptr==id.data()+id.size() && token>=0 && token<kQwen4VocabSize &&
                        seen.insert(token).second,"Invalid or duplicate logit_bias token ID");
                require(v.is_number() && v.as_double()>=-100 && v.as_double()<=100,"logit_bias must be in [-100,100]");
                bias.emplace_back(token,float(v.as_double()));
            }
        }
        think_temp=number(opts,"thinking_temperature",-1);
        dry=number(opts,"dry_multiplier",0);
        base=number(opts,"dry_base",1.75,1);
        allowed=number(opts,"dry_allowed_length",2,0,65536,true);
        window=number(opts,"dry_penalty_last_n",512,-1,65536,true);
        if (window==-1) window=65536;
        if (const auto* br=opts.find("dry_sequence_breakers")) {
            require(br->is_array() && br->size()<=64,"dry_sequence_breakers must be an array");
            for (const auto& b:br->as_array()) {
                require(b.is_string() && !b.empty() && b.as_string().size()<=256,"Invalid DRY sequence breaker");
                breakers.push_back(b.as_string());
            }
        } else breakers={"\n",":","\"","*"};
        xtc=number(opts,"xtc_probability",0,0,1);
        threshold=number(opts,"xtc_threshold",.1,0,.5);
        double range=number(opts,"dynatemp_range",0);
        double temp=opts.get("temperature").as_double(1);
        dmin=number(opts,"dynatemp_min",range?std::max(0.,temp-range):0.);
        dmax=number(opts,"dynatemp_max",range?temp+range:dmin);
        require(dmax>=dmin,"dynatemp_min cannot exceed dynatemp_max");
        exponent=number(opts,"dynatemp_exponent",1);
        smoothing=number(opts,"smoothing_factor",0);
        curve=number(opts,"smoothing_curve",1,-100,100);
        k=top_k;
        tfs=number(opts,"tfs",0,0,1);
        typical=number(opts,"typical",0,0,1);
        top_a=number(opts,"top_a",0,0,1);
        require(opts.get("_more_samplers").as_bool(true) ||
                (!narrow_filters() && !xtc && dmin==dmax && !smoothing),
                "Additional sampling filters require --more-samplers on");
        if (narrow_filters()) {
            // The regular greedy path drops top_k. Validate a supplied
            // width here and keep the greedy token selection unchanged.
            k=int(number(opts,"top_k",top_k,1,64,true));
            require(k>=1 && k<=64,"tfs, typical and top_a require top_k in [1,64]");
        }

        const auto& f=format(opts);
        auto type=f.get("type").as_string();
        if (!f.is_null()) require(type=="text" || type=="json_schema" || type=="json_object","Invalid response format");
        // Server policy comes only from defaults. options() deliberately
        // excludes these keys from the client-controlled field list.
        const bool custom=opts.contains("grammar") || opts.contains("grammar_schema");
        if (custom) require(opts.get("_gbnf_grammar").as_bool(true),
                            "grammar, grammar_schema require --gbnf-grammar on");
        const auto& spec=f.contains("json_schema")?f.get("json_schema"):f;
        const bool schema_format=type=="json_schema" || type=="json_object";
        if (!opts.get("_grammar").as_bool(true) && !custom &&
            (schema_format || opts.contains("json_schema")) &&
            !(type=="json_schema" && spec.get("strict").as_bool())) {
            const char* where=opts.get("output_config").contains("format")?"output_config.format":
                              opts.contains("output_format")?"text.format":"response_format";
            throw std::invalid_argument(std::string(where)+
                " json_schema and json_object (structured output) need grammar enabled or strict: true");
        }
        if (custom || schema_format || opts.contains("json_schema")) {
            answer=std::make_unique<grammar::Machine>();
            if (opts.contains("grammar")) answer->gbnf(opts.get("grammar").as_string());
            else if (const auto* schema=opts.find("grammar_schema")) {
                Value decoded;
                if (schema->is_string()) {
                    require(json::parse(schema->as_string(),decoded),"grammar_schema must contain JSON");
                    schema=&decoded;
                }
                require(schema->is_object(),"grammar_schema must be a JSON object");
                answer->schema(*schema);
            } else if (type=="json_object") answer->json_object();
            else if (type=="json_schema") {
                if (opts.contains("response_format"))
                    require(f.contains("json_schema") && !spec.get("name").as_string().empty(),"json_schema.name is required");
                require(!spec.contains("strict") || spec.get("strict").is_bool(),"strict must be boolean");
                auto& schema=spec.get("schema");
                require(schema.get("type").as_string()=="object","json_schema needs a root object schema");
                answer->schema(schema);
            } else answer->schema(opts.get("json_schema"));
        }
        Value tools;
        if (fmt && !fmt->tools_json.empty() && json::parse(fmt->tools_json,tools)) {
            require(!custom || tools.empty(),"A request cannot hold both tools and a grammar");
            bool strict=false;
            for (const auto& t:tools.as_array())
                strict|=t.get("strict").as_bool() || t.get("function").get("strict").as_bool();
            if (strict || (answer && !tools.empty())) {
                call=std::make_unique<grammar::Machine>();
                call->tools(tools);
                require(call->consume(call->initial(),prefix)>=0,"Tool prefix does not match grammar");
            }
        }
    }
    bool enabled() const {
        return call || answer || !bias.empty() || (thinking && think_temp>=0) || dry>0 ||
               narrow_filters() || xtc>0 || dmin!=dmax || smoothing>0;
    }

    // A forward Z scan of the reversed history yields every repeated suffix
    // in linear time, including heavily repetitive inputs.
    void dry_penalty(std::span<float> scores,Tokens prompt,Tokens history) const {
        int n=std::min<size_t>(window,prompt.size()+history.size());
        if (n<=allowed || n<=1) return;
        std::vector<int> rev;
        rev.reserve(n);
        for (int i=0;i<n;i++) {
            int v=size_t(i)<history.size()?history[history.size()-1-i]:prompt[prompt.size()+history.size()-1-i];
            auto bytes=tok.token_bytes(v);
            if (std::any_of(breakers.begin(),breakers.end(),[&](const auto& b){return bytes.find(b)!=bytes.npos;})) break;
            rev.push_back(v);
        }
        n=rev.size();
        std::vector<int> z(n);
        std::unordered_map<int,int> lengths;
        for (int i=1,l=0,r=0;i<n;i++) {
            if (i<r) z[i]=std::min(r-i,z[i-l]);
            while (z[i]+i<n && rev[z[i]]==rev[z[i]+i]) ++z[i];
            if (z[i]+i>r) {l=i; r=i+z[i];}
            if (z[i]>=allowed) lengths[rev[i-1]]=std::max(lengths[rev[i-1]],z[i]);
        }
        for (const auto& [v,len]:lengths)
            if (v>=0 && size_t(v)<scores.size()) scores[v]-=dry*std::min(1e10f,std::pow(base,float(len-allowed)));
    }

    bool filter(std::span<float> scores,Tokens prompt,Tokens history,float& temp,uint64_t seed) {
        Tokens body=history;
        bool open=thinking;
        if (open) {
            auto it=std::find(body.begin(),body.end(),kThinkCloseId);
            open=it==body.end();
            if (!open) body=body.subspan(size_t(it-body.begin())+1);
            // Qwen4 sometimes starts a call while thinking without first
            // emitting </think>. The call delimiter closes the reasoning phase.
            else if (call && std::find(body.begin(),body.end(),kToolCallOpenId)!=body.end())
                open=false;
        }
        if (open && think_temp>=0) temp=think_temp;
        for (auto [v,delta]:bias)
            scores[v]=delta<=-100?-INFINITY:scores[v]+delta;
        if (dry>0) dry_penalty(scores,prompt,history);
        if (!open && (answer || call)) {
            auto tag=std::find(body.begin(),body.end(),kToolCallOpenId);
            bool in_call=call && (!prefix.empty() || tag!=body.end());
            auto* machine=in_call?call.get():answer.get();
            if (machine) {
                int cursor=machine->initial();
                if (in_call) {
                    cursor=machine->consume(cursor,prefix);
                    if (tag!=body.end()) body=body.subspan(size_t(tag-body.begin()));
                }
                for (int id:body) {
                    cursor=machine->consume(cursor,tok.token_bytes(id));
                    if (cursor<0) return false;
                }
                const auto opening=scores[kToolCallOpenId];
                bool valid=machine->mask(tok,cursor,scores,in_call);
                if (call && !in_call && body.empty()) {
                    scores[kToolCallOpenId]=opening;
                    valid|=std::isfinite(opening);
                }
                if (!valid) return false;
            }
        }
        if (open && answer) {
            scores[kImEndId]=scores[kEndOfTextId]=scores[kToolCallOpenId]=-INFINITY;
        }
        const bool lists=narrow_filters() && (temp>0 || dmin!=dmax);
        if (lists || xtc>0 || dmin!=dmax || smoothing>0) {
            std::vector<int> ids;
            for (int i=0;i<int(scores.size());i++) if (std::isfinite(scores[i])) ids.push_back(i);
            if (ids.empty()) return false;
            auto cmp=[&](int a,int b){ return scores[a]>scores[b] || (scores[a]==scores[b] && a<b); };
            size_t count=k>0?std::min<size_t>(k,ids.size()):ids.size();
            std::partial_sort(ids.begin(),ids.begin()+count,ids.end(),cmp);
            for (size_t i=count;i<ids.size();i++) scores[ids[i]]=-INFINITY;
            ids.resize(count);
            std::vector<double> probs;
            auto normalize=[&] {
                double total=0;
                probs.clear();
                for (int v:ids) {probs.push_back(std::exp(double(scores[v]-scores[ids.front()]))); total+=probs.back();}
                for (double& p:probs) p/=total;
            };
            normalize();
            // Basalt/Kobold ordering on the descending top-k list. Each
            // operation sees a new distribution over the surviving IDs.
            auto truncate=[&](size_t n) {
                for (size_t i=n;i<ids.size();++i) scores[ids[i]]=-INFINITY;
                ids.resize(n);
                normalize();
            };
            if (lists && top_a>0 && ids.size()>1) {
                const float peak=float(probs.front());
                const float cut=top_a*peak*peak;
                for (size_t i=1;i<ids.size();++i) {
                    if (float(probs[i])<cut) {truncate(i);break;}
                }
            }
            if (lists && tfs>0 && tfs<1 && ids.size()>2) {
                // The threshold is z itself, applied to the normalized
                // absolute second differences. Preserve at least one ID.
                std::array<double,64> curvature{};
                double sum=0;
                for (size_t i=0;i+2<ids.size();++i) {
                    curvature[i]=std::abs((probs[i]-probs[i+1])-(probs[i+1]-probs[i+2]));
                    sum+=curvature[i];
                }
                if (sum>1e-6) {
                    double covered=0;
                    for (size_t i=0;i+2<ids.size();++i) {
                        covered+=curvature[i]/sum;
                        if (i && covered>tfs) {truncate(i);break;}
                    }
                }
            }
            if (lists && typical>0 && typical<1 && ids.size()>1) {
                // Typical sampling may drop the modal token. Select by
                // distance from entropy, then restore the original rank.
                double entropy=0;
                for (double p:probs) if (p>0) entropy-=p*std::log(p);
                std::array<std::pair<float,size_t>,64> rank{};
                for (size_t i=0;i<ids.size();++i) {
                    float p=float(probs[i]);
                    rank[i]={p>0?std::abs(-std::log(p)-float(entropy)):INFINITY,i};
                }
                std::sort(rank.begin(),rank.begin()+ids.size());
                std::array<bool,64> keep{};
                float mass=0;
                for (size_t i=0;i<ids.size();++i) {
                    size_t j=rank[i].second;
                    keep[j]=true;
                    mass+=float(probs[j]);
                    if (mass>typical) break;
                }
                size_t n=0;
                for (size_t i=0;i<ids.size();++i) {
                    if (keep[i]) ids[n++]=ids[i];
                    else scores[ids[i]]=-INFINITY;
                }
                ids.resize(n);
                normalize();
            }
            if (xtc>0) {
                uint64_t z=seed+0x9e3779b97f4a7c15ULL*(1+history.size()+prompt.size());
                z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
                z=(z^(z>>27))*0x94d049bb133111ebULL;
                if (double((z^(z>>31))>>11)*0x1p-53<xtc) {
                    size_t skip=0;
                    while (skip+1<ids.size() && probs[skip+1]>=threshold) scores[ids[skip++]]=-INFINITY;
                    ids.erase(ids.begin(),ids.begin()+skip);
                    normalize();
                }
            }
            if (dmin!=dmax && ids.size()>1) {
                double entropy=0;
                for (double p:probs) if (p>0) entropy-=p*std::log(p);
                temp=dmin+(dmax-dmin)*std::pow(std::clamp(entropy/std::log(double(ids.size())),0.,1.),exponent);
            }
            if (smoothing>0 && temp>0) {
                float peak=scores[ids.front()];
                for (int v:ids) {
                    float gap=(scores[v]-peak)/temp;
                    scores[v]=smoothing*gap*gap*((curve-1)*gap-(3-curve))*.5f;
                }
                temp=1;
            }
        }
        return true;
    }
};

using Guard=decltype(GenerateRequest::guard);
inline Guard thought_guard(const Value& opts,const FormattedPrompt* fmt,const Tokenizer& tok,int max_new) {
    if (!fmt || !fmt->thinking_enabled) return {};
    int loop=number(opts,"thinking_loop_tokens",256,0,1048576,true);
    int code=number(opts,"thinking_max_codeblocks",0,0,1048576,true);
    bool force=opts.get("force_call_on_reopen").as_bool() && !fmt->tools_json.empty() && fmt->tools_json!="[]";
    int budget=number(opts,"reasoning_budget_tokens",0,-1,1048576,true);
    if (const auto* room=opts.find("answer_room"); room && room->as_string()!="auto") {
        int n=number(opts,"answer_room",0,0,1048576,true);
        int limit=std::max(1,max_new-n);
        if (budget<=0 || limit<budget) budget=limit;
    }
    auto mode=opts.get("reasoning_wrap_up").as_string_or("model");
    require(mode=="model" || mode=="bare","Invalid reasoning_wrap_up");
    auto wrap=budget>0 && mode=="model"?
        tok.encode("\n\nI have thought enough. I will now give my answer.</think>\n\n",true):
        std::vector<int32_t>{};
    if (!budget && !code && !force && !loop) return {};
    return [=,&tok,closed=false,repeat=0,fences=0,ticks=0,prev=-1,seen=size_t(0),wrapping=size_t(0),call=false]
           (Tokens h,int max) mutable -> int32_t {
        if (call) { call=false; return kToolCallOpenId; }
        if (wrapping>0 && wrapping<wrap.size()) {
            if (!h.empty() && h.back()==kThinkCloseId && wrap[wrapping-1]!=kThinkCloseId)
                wrapping=wrap.size();
            else return wrap[wrapping++];
        }
        for (;seen<h.size();seen++) {
            int id=h[seen];
            if (id==kThinkCloseId) closed=true;
            if (closed && force && id==kThinkOpenId) { call=true; ++seen; return kThinkCloseId; }
            if (closed) continue;
            repeat=id==prev?repeat+1:1;
            prev=id;
            if (code) for (char c:tok.token_bytes(id)) {
                ticks=c=='`'?ticks+1:0;
                if (ticks==3) ++fences;
            }
        }
        if (!closed) {
            if ((loop && repeat>=loop) || (code && fences>=2*code)) return kThinkCloseId;
            if (budget>0 && int(h.size())>=budget) {
                if (mode=="model" && !wrap.empty() && h.size()+wrap.size()<size_t(max)) return wrap[wrapping++];
                return kThinkCloseId;
            }
        }
        return -1;
    };
}

inline bool configure(SamplingParams& sp,Guard& guard,const Value& opts,const FormattedPrompt* fmt,
                      const Tokenizer& tok,int max_new,std::string& error) {
    try {
        auto f=std::make_shared<Filter>(tok);
        f->init(opts,fmt,sp.top_k);
        if (f->answer) require(!opts.get("ignore_eos").as_bool(),"ignore_eos conflicts with constrained generation");
        if (f->enabled()) sp.transform=[f](std::span<float> logits,Tokens p,Tokens h,float& temp,uint64_t seed) {
            return f->filter(logits,p,h,temp,seed);
        };
        guard=thought_guard(opts,fmt,tok,max_new);
        return true;
    } catch (const std::exception& e) { error=e.what(); return false; }
}
} // namespace sf::sampling
