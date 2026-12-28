// Members of HttpServer::Impl. Only admitted requests may borrow a loaded engine.
// A paused server keeps its HTTP pool alive while the last admission drains.
    using J = json::Value;
    api::Telemetry telemetry;
    mutable std::mutex gate;
    int admissions=0, reserve_mib=0;
    std::condition_variable admit_cv;
    std::deque<Live*> waiting;
    int admitted=0;
    bool drain_unload=false;
    std::atomic<bool> paused{false}, unloaded{false}, changing{false};

    std::mutex log_mu;
    uint64_t log_seq=0;
    std::deque<J> logs;
    void log(std::string_view text) {
        std::lock_guard lock(log_mu);
        if(logs.size()==512) logs.pop_front();
        logs.push_back(api::object({{"id",++log_seq},{"time",wall_epoch_s()},{"text",text}}));
    }
    J read_logs(uint64_t& cursor,uint64_t limit=500) {
        std::lock_guard lock(log_mu);
        J lines=J::array(), entries=J::array();
        const bool reset=cursor>log_seq;
        if(reset) cursor=0;
        if(log_seq>limit) cursor=std::max(cursor,log_seq-limit);
        for(const auto& e:logs) if(uint64_t(e.get("id").as_int())>cursor) {
            entries.push_back(e);
            lines.push_back(e.get("text"));
        }
        cursor=log_seq;
        return api::object({{"lines",lines},{"entries",entries},{"next",cursor},{"last",cursor},
                            {"reset",reset},{"instance_id",std::to_string(start_epoch_s)}});
    }

    std::mutex live_mu;
    std::deque<std::shared_ptr<Live>> requests;
    std::deque<std::string> finished;
    std::unordered_map<std::string,std::weak_ptr<std::mutex>> session_locks;

    std::string session(const HttpRequest& r,const J& body) const {
        for(auto& key:cfg.session_headers)
            if(!r.header(key).empty()) return std::string(r.header(key).substr(0,256));
        for(auto k:{"x-opencode-session-id","x-opencode-session","x-session-id","x-session-affinity",
                    "x-claude-code-session-id","x-grok-conv-id","x-llm-flow-id","x-grok-session-id","session_id"})
            if(!r.header(k).empty()) return std::string(r.header(k).substr(0,256));
        return body.get("session_id").as_string().substr(0,256);
    }

    J answer(const HttpRequest& req,const J& body,int& status) {
        auto err=[&](int c,std::string_view code,std::string_view message,std::string_view state=""){
            status=c;
            auto info=api::object({{"type",c==404?"not_found_error":"invalid_request_error"},{"code",code},{"message",message}});
            if (!state.empty()) info.set("state",state);
            return api::object({{"error",info}});
        };
        const auto& key=body.get("request_id");
        if(!key.is_null()&&!key.is_string()) return err(400,"invalid_request_id","request_id must be a string");
        auto id=key.as_string();
        auto sid=session(req,body);
        if(id.empty() && sid.empty()) id=std::string(req.header("x-client-request-id"));
        if(id.empty() && sid.empty()) return err(400,"no_target","Specify request_id or session_id");
        std::lock_guard lock(live_mu);
        for(auto it=requests.rbegin();it!=requests.rend();++it) {
            auto& r=**it;
            if(r.phase==Live::Raw) continue;
            if(id.empty()?sid!=r.session:(id!=r.id && id!=r.client)) continue;
            const auto phase=r.phase.load();
            if(phase==Live::Answering || phase==Live::Raw)
                return err(409,"not_thinking","Request is not thinking",Live::name(phase));
            r.signal->store(true);
            return api::object({{"object","answer_now"},{"request_id",r.id},{"state",Live::name(phase)}});
        }
        if(id.empty()) return err(404,"unknown_session","No running request for this session");
        if(std::find(finished.begin(),finished.end(),id)!=finished.end())
            return err(409,"not_thinking","Request has finished","finished");
        return err(404,"unknown_request","Unknown request ID");
    }

    J slots() {
        J rows=J::array();
        std::scoped_lock lock(gate,live_mu);
        if(unloaded || changing) return rows;
        for(int i=0;i<backend.max_running;++i) {
            auto it=std::find_if(requests.begin(),requests.end(),[&](auto& r){ return r->slot==i; });
            bool active=it!=requests.end();
            auto row=api::object({{"id",i},{"is_processing",active},{"n_ctx",backend.max_context},{"ctx_used",0}});
            if(active) {
                auto& r=**it;
                row.set("request_id",r.id);
                row.set("state",Live::name(r.phase.load()));
                row.set("n_decoded",r.tokens.load());
                row.set("n_prefilled",r.prefilled.load());
                row.set("ctx_used",r.prefilled.load()+r.tokens.load());
            }
            rows.push_back(std::move(row));
        }
        return rows;
    }

    struct Admission {
        Impl& srv;
        std::shared_ptr<std::mutex> pin;
        std::unique_lock<std::mutex> held;
        std::shared_ptr<Live> ref;
        bool active=false;
        bool counted=false;
        int refusal=0;
        explicit Admission(Impl& s):srv(s){}
        bool open(const HttpRequest& req, bool chat, bool raw) {
            J body;
            const bool registry=srv.model_count()>1;
            if(registry || srv.unloaded || req.body.find("session_id")!=std::string::npos) {
                if(!json::parse(req.body,body) || !body.is_object()) {
                    refusal=400;
                    return false;
                }
            }
            {
                std::unique_lock lock(srv.gate);
                if(srv.paused) return false;
                size_t target=srv.resident;
                if(registry && !body.get("model").is_null()) {
                    if(!body.get("model").is_string()) { refusal=400; return false; }
                    target=srv.index_of(body.get("model").as_string());
                    if(target==srv.model_count()) { refusal=404; return false; }
                }
                refusal=srv.select_locked(lock,target);
                if(refusal) return false;
                ++srv.admissions;
                active=true;
            }
            if(!chat && !raw) return true;
            auto r=std::make_shared<Live>();
            r->session=srv.session(req,body);
            r->client=std::string(req.header("x-client-request-id").substr(0,256));
            r->key="req_"+std::to_string(++srv.req_seq);
            if (req.path=="/v1/responses" || req.path=="/responses") r->id=new_response_id();
            else r->id=(req.path=="/v1/messages"?"msg_":(raw?"cmpl-":"chatcmpl-"))+r->key;
            if(raw) r->phase=Live::Raw;
            r->preview=req.body.substr(0,16384);
            while(!r->preview.empty() && (uint8_t(r->preview.back())>=128)) r->preview.pop_back();
            {
                std::lock_guard lock(srv.live_mu);
                if(!r->session.empty() && req.header("x-session-conversations")=="1") {
                    r->pinned=true;
                    auto& slot=srv.session_locks[r->session];
                    pin=slot.lock();
                    if(!pin) slot=pin=std::make_shared<std::mutex>();
                }
                srv.requests.push_back(r);
            }
            ref=r;
            tls_live=r;
            response_headers+="X-Request-Id: "+r->id+"\r\n";
            srv.log(r->id+" "+req.path+" queued");
            if (srv.cfg.max_queue>0 || srv.cfg.queue_timeout>0) {
                std::unique_lock lock(srv.gate);
                if(pin) held=std::unique_lock<std::mutex>(*pin,std::defer_lock);
                const auto room=[&] {
                    return srv.admitted<std::max(1,srv.backend.max_running) && (!pin || held.try_lock());
                };
                if(!srv.waiting.empty() || !room()) {
                    if(srv.cfg.max_queue>0 && srv.waiting.size()+srv.transfers.size()>=size_t(srv.cfg.max_queue)) {
                        refusal=429;
                        return false;
                    }
                    srv.waiting.push_back(r.get());
                    auto ready=[&] {
                        return srv.stopping || (srv.waiting.front()==r.get() && room());
                    };
                    bool ok=true;
                    if(srv.cfg.queue_timeout>0) {
                        auto timeout=std::chrono::duration<double>(std::min(srv.cfg.queue_timeout,31536000.));
                        ok=srv.admit_cv.wait_for(lock,timeout,ready);
                    } else srv.admit_cv.wait(lock,ready);
                    std::erase(srv.waiting,r.get());
                    srv.admit_cv.notify_all();
                    if(!ok || srv.stopping) {
                        refusal=503;
                        return false;
                    }
                }
                ++srv.admitted;
                counted=true;
            } else if (pin) held=std::unique_lock(*pin);
            if(chat) r->phase=Live::Prompt;
            return true;
        }
        ~Admission() {
            if(!active) return;
            if(ref) {
                std::lock_guard lock(srv.live_mu);
                std::erase(srv.requests,ref);
                if(ref->phase!=Live::Raw) {
                    srv.finished.push_back(ref->id);
                    if(!ref->client.empty()) srv.finished.push_back(ref->client);
                    while(srv.finished.size()>1024) srv.finished.pop_front();
                }
                if(pin && pin.use_count()==1) srv.session_locks.erase(ref->session);
                tls_live.reset();
            }
            std::lock_guard lock(srv.gate);
            if(counted) {
                if(held.owns_lock()) held.unlock();
                --srv.admitted;
                srv.admit_cv.notify_all();
            }
            if(--srv.admissions==0) {
                srv.last_used=steady_ms();
                if(srv.drain_unload) srv.release_locked();
                srv.admit_cv.notify_all();
            }
        }
    };
    // The admission count protects the tokenizer as well as the engine.
    // Read resident and profile() only with gate held or an active admission.
    size_t resident=0;
    std::vector<ServerConfig> policies;
    std::vector<int> reserves;
    std::deque<uint64_t> transfers;
    uint64_t next_transfer=0;
    int64_t last_used=0;
    bool sleeping=false;

    const ServerConfig& policy(size_t i) const {
        return policies.empty()?cfg:policies[i];
    }
    const ServerConfig& profile() const { return policy(resident); }
    size_t model_count() const { return std::max<size_t>(1,cfg.models.size()); }
    size_t index_of(std::string_view alias) const {
        for(size_t i=0;i<model_count();++i) if(policy(i).model_alias==alias) return i;
        return model_count();
    }
    void init_models() {
        auto common=cfg;
        common.models.clear();
        for(const auto& model:cfg.models) {
            auto& p=policies.emplace_back(common);
            p.model_alias=model.engine.model_alias;
            p.default_sampling_json=model.default_sampling_json;
            p.default_reasoning_effort=model.default_reasoning_effort;
            p.default_max_tokens=model.default_max_tokens;
            p.fit_max_tokens=model.fit_max_tokens;
            p.vision_dynamic=model.engine.vision_dynamic;
            p.video_max_tokens=model.video_max_tokens;
            p.min_free_vram_mib=model.min_free_vram_mib;
            p.idle_unload=model.idle_unload;
            p.idle_sleep=model.idle_sleep;
            reserves.push_back(model.engine.vram_reserve_mib);
        }
        if(reserves.empty()) reserves.push_back(backend.reserve_mib);
        set_resident(0,reserves[0]);
        last_used=steady_ms();
        unloaded=cfg.lazy;
    }
    void set_resident(size_t index,int reserve) {
        resident=index;
        reserve_mib=reserves[index]=reserve;
        if(!cfg.models.empty()) {
            auto& config=cfg.models[index].engine;
            backend.max_context=config.max_context;
            backend.max_running=config.max_running;
            backend.reserve_mib=config.vram_reserve_mib;
        }
    }
    J provider_info() const {
        return api::object({{"engine_provider",cfg.engine_provider},{"vision_provider",cfg.vision_provider},
            {"gpu_mode",cfg.gpu_mode},{"gpu_share",cfg.gpu_share},{"pool_spread",cfg.pool_spread},
            {"max_loaded_models",cfg.max_loaded_models},{"model_cache_mib",cfg.model_cache_mib},
            {"resident_limit",1},{"lazy",cfg.lazy},{"debug",cfg.debug}});
    }
    void debug(std::string detail) {
        if(!cfg.debug) return;
        std::fprintf(stderr,"[superfast:debug] %s\n",detail.c_str());
        log("debug "+detail);
    }
    void release_locked(bool sleep=false) {
        drain_unload=false;
        if(backend.unload && !unloaded) backend.unload();
        unloaded=true;
        sleeping=sleep;
        log(profile().model_alias+(sleep?" asleep":" unloaded"));
    }
    void idle_tick() {
        std::lock_guard lock(gate);
        if(starting || stopping || changing || paused || admissions || !transfers.empty() ||
           (!backend.load_model && !backend.reload)) return;
        const auto& current=profile();
        const int64_t elapsed=steady_ms()-last_used;
        if(current.idle_unload>0 && elapsed>=1000*current.idle_unload && (!unloaded||sleeping))
            release_locked();
        else if(current.idle_sleep>0 && elapsed>=1000*current.idle_sleep && !unloaded)
            release_locked(true);
    }

    // Only one worker can mutate the engine. The gate is released while the
    // callback runs so health, logs and stop remain responsive.
    bool load_locked(std::unique_lock<std::mutex>& lock,size_t target,int reserve) {
        if(target!=resident && !backend.load_model) return false;
        const bool restore=!unloaded;
        const bool was_asleep=sleeping;
        if(restore) release_locked();
        changing=true;
        const auto previous=resident;
        const auto prev_reserve=reserve_mib;
        const auto started=steady_ms();
        lock.unlock();
        auto attempt=[&](size_t index,int mib) {
            try {
                const auto& model=policy(index);
                if(cfg.debug) debug("loading model="+model.model_alias+" reserve_mib="+std::to_string(mib));
                if(model.min_free_vram_mib>0) {
                    int64_t used=0,total=0;
                    read_system_mem_mib(used,total);
                    if(total-used<model.min_free_vram_mib) {
                        log(model.model_alias+" needs more available memory");
                        return false;
                    }
                }
                std::string err;
                bool ok=backend.load_model ? backend.load_model(index,mib,err)
                         : backend.reload ? backend.reload(mib,err)
                         : !cfg.lazy && !backend.unload && index==previous;
                if(!ok) return false;
                if(backend.load_model) {
                    if(!tokenizer || !tokenizer->loaded()) {
                        if(backend.unload) backend.unload();
                        return false;
                    }
                    sam_literals=build_sam_literals(*tokenizer);
                }
                return true;
            } catch(...) {
                if(backend.unload) backend.unload();
                return false;
            }
        };
        bool ok=attempt(target,reserve);
        bool rollback=!ok && restore && !stopping && attempt(previous,prev_reserve);
        lock.lock();
        if(backend.load_model && (ok || rollback)) {
            std::lock_guard cache_lock(encoding_mu);
            encodings.clear();
            prepared_bodies.clear();
        }
        if(ok) {
            if(previous!=target) response_history.clear();
            set_resident(target,reserve);
        }
        changing=false;
        unloaded=!ok && !rollback;
        sleeping=unloaded && was_asleep;
        last_used=steady_ms();
        admit_cv.notify_all();
        log(policy(target).model_alias+(ok?" loaded":rollback?" load failed, previous model restored":" load failed"));
        if(cfg.debug) debug("load model="+policy(target).model_alias+" ok="+std::to_string(ok)+
                            " elapsed_ms="+std::to_string(last_used-started));
        return ok;
    }

    // Queue a cross-model transfer before draining. Subsequent borrowers of
    // the old model may not keep overtaking the waiting model indefinitely.
    int select_locked(std::unique_lock<std::mutex>& lock,size_t target,bool command=false) {
        if(stopping || (!command && paused)) return 503;
        const auto ready=[&] {
            return !changing && (admissions==0 || (resident==target && !unloaded));
        };
        if(!transfers.empty() || !ready()) {
            if(cfg.max_queue>0 && waiting.size()+transfers.size()>=size_t(cfg.max_queue)) return 429;
            const auto turn=++next_transfer;
            transfers.push_back(turn);
            const auto parked=[&] {
                return stopping || (!command && paused) || (transfers.front()==turn && ready());
            };
            bool ok=true;
            if(cfg.queue_timeout>0)
                ok=admit_cv.wait_for(lock,std::chrono::duration<double>(std::min(cfg.queue_timeout,31536000.)),parked);
            else admit_cv.wait(lock,parked);
            std::erase(transfers,turn);
            admit_cv.notify_all();
            if(!ok || stopping || (!command && paused)) return 503;
        }
        if((unloaded || resident!=target) && !load_locked(lock,target,reserves[target])) return 503;
        last_used=steady_ms();
        return stopping?503:0;
    }

    J control(const std::string& path,const J& body,int& status) {
        auto fail=[&](int c,std::string_view text) {
            status=c;
            return api::object({{"error",api::object({{"message",text},{"type",c>=500?"server_error":"invalid_request_error"}})}});
        };
        std::unique_lock lock(gate);
        if(changing) return fail(409,"Model loading in progress");
        const auto& name=body.get("model");
        if(!name.is_null() && !name.is_string()) return fail(400,"model must be a string");
        const size_t target=name.is_null()?resident:index_of(name.as_string());
        if(target==model_count()) return fail(404,"Model not found");
        const bool release=path=="/sleep" || path.ends_with("/unload");
        const bool resize=path=="/v1/vram";
        if((release || resize || path=="/pause") && target!=resident)
            return fail(409,"Requested model is not resident");
        if(path=="/pause") {
            if(body.contains("unload")&&!body.get("unload").is_bool()) return fail(400,"unload must be boolean");
            paused=true;
            admit_cv.notify_all();
            if(body.get("unload").as_bool()) {
                drain_unload=true;
                if(!admissions) release_locked();
            }
            log("Server paused");
            return api::object({{"status","paused"},{"unload",drain_unload?"pending":(unloaded?"unloaded":"resident")}});
        }
        if(release) {
            if(admissions) return fail(409,"Requests are running");
            paused=true;
            admit_cv.notify_all();
            release_locked(path=="/sleep");
            return api::object({{"status",sleeping?"asleep":"unloaded"},{"loaded",false}});
        }
        if(resize) {
            auto& v=body.get(body.contains("reserve_mib")?"reserve_mib":"vram_reserve_mib");
            if(!v.is_null() && (!v.is_int() || v.as_int()<0 || v.as_int()>2147483647))
                return fail(400,"reserve_mib must be a nonnegative integer or null");
            const int next=int(v.as_int(backend.reserve_mib));
            if(next!=reserve_mib) {
                if(admissions) return fail(409,"Requests are running");
                int64_t used=0,total=0;
                read_system_mem_mib(used,total);
                if(total && next>=total) return fail(400,"Reserve exceeds total memory");
                if(unloaded) reserves[resident]=reserve_mib=next;
                else if(!load_locked(lock,resident,next))
                    return fail(503,unloaded?"Model reload failed":"Reload failed. The previous reserve was restored.");
            }
            return api::object({{"status","applied"},{"loaded",!unloaded},{"reserve_mib",reserve_mib}});
        }
        if(int code=select_locked(lock,target,true))
            return fail(code,code==429?"Model queue full":"Model load failed or timed out");
        drain_unload=false;
        paused=false;
        log("Server resumed");
        return api::object({{"status",path=="/wake"?"awake":"loaded"},
                            {"loaded",true},{"reserve_mib",reserve_mib},{"model",profile().model_alias}});
    }

    J props(std::string_view model={}) {
        std::lock_guard lock(gate);
        const auto i=model.empty()?resident:index_of(model);
        const auto& current=policy(i);
        int ctx=cfg.models.empty()?backend.max_context:cfg.models[i].engine.max_context;
        int running=cfg.models.empty()?backend.max_running:cfg.models[i].engine.max_running;
        const bool video=current.vision_dynamic && ::access("/usr/bin/ffmpeg",X_OK)==0;
        J capabilities=api::list({"answer_now","logprobs","documents"});
        if(video) capabilities.push_back("video");
        J params;
        json::parse(current.default_sampling_json,params);
        auto defaults=api::object({{"temperature",.6},{"top_p",.95},{"top_k",20},{"min_p",0},
            {"repeat_penalty",1},{"presence_penalty",0},{"frequency_penalty",0}});
        for(auto& [key,value]:defaults.as_object()) if(!params.contains(key)) params.set(key,value);
        params.set("n_predict",-1);
        params.set("repeat_last_n",params.get("penalty_last_n").as_int(64));
        return api::object({
            {"default_generation_settings",api::object({{"n_ctx",ctx},{"params",params}})},
            {"total_slots",running},{"model_alias",current.model_alias},
            {"models_autoload",cfg.lazy || model_count()>1 || current.idle_sleep>0 || current.idle_unload>0},
            {"is_sleeping",i!=resident || unloaded.load()},{"runtime",provider_info()},
            {"modalities",api::object({{"vision",current.vision_dynamic},{"video",video}})},
            {"chat_template_caps",api::object({{"supports_tools",true},{"supports_tool_calls",true},
                                              {"supports_parallel_tool_calls",true},{"supports_system_role",true}})},
            {"basalt",api::object({{"version","0.10.0"},{"capabilities",capabilities}})}});
    }

    J trace() {
        auto st=current_engine_stats();
        auto steps=J::array();
        for(auto& x:st.decode_trace) steps.push_back(api::object({
            {"monotonic_us",x.monotonic_us},{"running",x.running},{"outstanding",x.outstanding},
            {"rows",x.rows},{"bucket",x.bucket},{"committed",x.committed},{"host_ms",x.elapsed_ms}}));
        uint64_t cursor=0;
        return api::object({{"events",read_logs(cursor).get("entries")},{"decode_steps",steps},{"slots",slots()}});
    }

    std::atomic<int> stream_clients{0};
    void events(int fd,bool& keep_alive,bool logs_only,uint64_t cursor=0,uint64_t limit=500) {
        keep_alive=false;
        struct Subscription {
            std::atomic<int>& count;
            ~Subscription(){--count;}
        } subscription{stream_clients};
        if(++stream_clients>std::min(8,cfg.worker_threads-2))
            return send_openai_error(fd,503,"Too many dashboard streams","server_error",false,2000);
        SseStreamWriter stream(fd,false,std::min(5000,cfg.socket_io_timeout_ms),true);
        if(!stream.begin_headers()) return;
        while(!stopping && !peer_closed_read(fd)) {
            auto payload=logs_only?read_logs(cursor,limit):root_status();
            if(!logs_only) payload.set("slots",slots());
            if(!stream.write_typed_event(logs_only?"logs":"state",payload.dump())) break;
            for(int i=0;i<10 && !stopping;++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        stream.finish(false);
    }

    // The index contains only guides and operation schemas compiled into this
    // executable. A client path is a key, never a filesystem path.
    J api_docs(const HttpRequest& req,int& status) {
        struct Page {
            std::string path,heading,snippet,content;
            std::string heading_lower,content_lower;
        };
        static const auto pages=[] {
            std::vector<Page> index;
            auto add=[&](std::string path,std::string title,std::string summary,std::string detail) {
                auto body="# "+title+"\n\n"+summary+"\n\n"+detail;
                index.push_back({path,title,summary,body,to_lower_ascii(title+" "+path),to_lower_ascii(body)});
            };
            add("quickstart.md","Playground and streaming chat",
                "Choose a thinking effort and output limit, then send a message to the local model.",
                R"GUIDE(Use New chat to clear the conversation. If the server requires authentication, enter the API key and press Connect. The page keeps it in this tab only.

Send a POST request with application/json to /v1/chat/completions.

{"messages":[{"role":"user","content":"Explain KV caching in one sentence."}],"stream":true,"max_tokens":256}

Read the data lines of the event stream. The reasoning_content field carries the model's reasoning and content carries its answer. A final [DONE] closes the stream.)GUIDE");
            add("reasoning.md","Reasoning and Answer Now",
                "End thinking early without cancelling the answer.",
                R"GUIDE(Choose a reasoning effort other than none. Press Answer Now while the request is queued, prefilling or thinking. Stop cancels the entire response.

For an API client, set X-Client-Request-Id when starting the request. POST the following body to /v1/answer_now using the same ID.

{"request_id":"example-request"}

A finished request returns 409. A session_id also works and selects the newest request of that session.)GUIDE");
            add("controls.md","Model lifecycle and KV cache",
                "Pause admission, release model memory, wake the engine or clear saved prefixes.",
                R"GUIDE(Pause lets existing requests finish. A new generation receives HTTP 503 and Retry-After. POST {"unload":true} to /pause to release the model once active requests finish. Use Wake to resume.

Sleep and Unload release the engine when idle. Clear cache forgets shared prefixes. It leaves the request monitor and usage counters intact.

Set --web-port to keep administration on a separate loopback port. The API port continues to handle generation.)GUIDE");
            add("usage.md","Pricing and usage totals",
                "Estimate token costs in USD and inspect Prometheus counters.",
                R"GUIDE(Set prices per million tokens in Controls & pricing. An empty cache rate follows the input price. Cache hits and newly processed prompt tokens are counted separately. Set --totals-file to carry usage across restarts.

GET /metrics returns JSON. GET /metrics?format=prometheus exposes token and request counters, queue time, first-token latency, per-token time and request duration.)GUIDE");
            add("attachments.md","Documents, images and tools",
                "Attach files to a message or inspect tool calls.",
                R"GUIDE(Choose text, PDF, DOCX, PPTX or XLSX files. The server extracts embedded text. Scanned pages require a text layer.

Start the server with --vision dynamic for image input. Video and WebP require FFmpeg. The page sends files to this server only when you submit a message.

Enter an array of function definitions under Tool definitions. The console displays generated calls for review and does not execute them.)GUIDE");
            const auto schemas=api::schemas();
            for(auto& op:api::operations) {
                std::string heading=std::string(op.input.empty()?"GET ":"POST ")+std::string(op.path);
                std::string detail;
                if(!op.input.empty()) detail="Request schema\n\n"+schemas.get(op.input).dump(true)+"\n\n";
                detail+="Response schema\n\n"+schemas.get(op.output).dump(true);
                add(std::string(op.name)+".md",heading,std::string(op.summary),detail);
            }
            return index;
        }();
        auto fail=[&](int code,std::string_view message) {
            status=code;
            return api::object({{"error",api::object({{"message",message}})}});
        };
        if(req.path=="/api/docs/read") {
            auto key=query_param(req.query,"path");
            auto section=query_param(req.query,"section");
            for(auto& p:pages) if(p.path==key) {
                auto want=trim_ascii(section);
                while(want.starts_with('#')) want.remove_prefix(1);
                if(!section.empty() && !iequals_ascii(trim_ascii(want),p.heading)) return fail(404,"Section not found");
                return api::object({{"path",key},{"title",p.heading},{"heading",p.heading},{"text",p.content},
                    {"content",p.content},{"body",p.content},{"truncated",false},{"section",section.empty()?J{}:J(section)}});
            }
            return fail(400,"Select a document from the built-in index");
        }
        auto query=to_lower_ascii(query_param(req.query,"q"));
        if(query.size()>512) return fail(400,"Query exceeds 512 bytes");
        std::istringstream input(query);
        std::vector<std::string> terms;
        for(std::string word;terms.size()<16 && (input>>word);) terms.push_back(word);
        if(terms.empty()) return fail(400,"Enter a search term");
        std::vector<std::pair<int,const Page*>> hits;
        for(auto& p:pages) {
            int score=0;
            for(auto& term:terms) {
                if(p.heading_lower.find(term)!=std::string::npos) score+=8;
                else if(p.content_lower.find(term)!=std::string::npos) score+=2;
            }
            if(score) hits.emplace_back(score,&p);
        }
        std::stable_sort(hits.begin(),hits.end(),[](auto a,auto b){return a.first>b.first;});
        auto rows=J::array();
        for(auto& hit:hits) {
            auto& p=*hit.second;
            rows.push_back(api::object({{"path",p.path},{"title",p.heading},{"heading",p.heading},{"snippet",p.snippet}}));
            if(rows.size()==16) break;
        }
        return api::object({{"results",rows}});
    }

    void dispatch_request(const std::shared_ptr<ConnState>& cs, HttpRequest& req, bool& keep_alive) {
        const int fd=cs->fd, timeout=cfg.socket_io_timeout_ms;
        const auto& path=req.path;
        if(path.starts_with("/v1/v1/messages")) req.path.erase(0,3);
        if(path=="/api/cache/clear") req.path="/v1/cache/clear";
        if(path.starts_with("/models/") && path!="/models/load" && path!="/models/unload") req.path="/v1"+path;
        if(path=="/v1/tokenize" || path=="/v1/detokenize" || path=="/v1/apply-template") req.path.erase(0,3);
        if(path=="/chat/completions" || path=="/completions" || path=="/responses") req.path="/v1"+path;
        auto json_reply=[&](int status,const J& data){ send_json(fd,status,data,keep_alive,timeout); };
        auto fail=[&](int status,std::string_view message,std::string_view type="invalid_request_error",
                      std::string_view code="invalid_request") {
            json_reply(status,api::object({{"error",api::object({
                {"message",message},{"code",code},{"type",type},{"param",nullptr}})}}));
        };
        auto page=[&](std::string_view bytes,std::string_view type="text/html; charset=utf-8"){
            send_http_response(fd,200,type,bytes,keep_alive,timeout);
        };
        auto is=[&](std::initializer_list<std::string_view> names){
            return std::find(names.begin(),names.end(),path)!=names.end();
        };
        const bool common=is({"/health","/api/health","/openapi.json","/docs","/redoc"});
        const bool lifecycle=is({"/sleep","/wake","/pause","/load","/unload","/v1/load","/v1/unload",
                                 "/models/load","/models/unload","/v1/vram"});
        const bool admin=lifecycle||is({"/api/pricing","/api/totals-reset","/api/monitor/clear","/v1/trace","/v1/cache/clear"});
        const bool web=admin||is({"/web","/","/api-monitor","/status","/api/logs","/api/logs/stream",
            "/api/state/stream","/api/docs/search","/api/docs/read","/api/salty/config","/api/monitor"})||path.starts_with("/web/");
        if(cfg.web_port>0 && !common && web!=cs->web) return fail(404,"Unknown endpoint","not_found_error","not_found");

        auto origin=req.header("origin");
        auto host=req.header("host");
        auto hostname=host.substr(0,host.find(':'));
        if(cfg.api_key.empty() && !host.empty() && !iequals_ascii(hostname,"localhost")
            && !iequals_ascii(hostname,cfg.host)
            && !(cfg.web_port>0 && iequals_ascii(hostname,cfg.web_host))
            && std::none_of(cfg.allowed_hosts.begin(),cfg.allowed_hosts.end(),[&](const auto& name){
                return name=="*" || iequals_ascii(hostname,name);
            })) {
            // An arbitrary DNS name must not confer same-origin access to the
            // keyless console merely because it resolves to a local address.
            in_addr literal{};
            if(hostname.find('\0')!=hostname.npos ||
                    ::inet_pton(AF_INET,std::string(hostname).c_str(),&literal)!=1)
                return fail(403,"Unrecognized host","forbidden","invalid_host");
        }
        auto web_origin=std::string(hostname)+":"+std::to_string(cfg.web_port);
        auto matches=[&](std::string_view domain) {
            return (origin.starts_with("http://")&&origin.substr(7)==domain)||
                   (origin.starts_with("https://")&&origin.substr(8)==domain);
        };
        bool allow=origin.empty() || matches(host) ||
            (cfg.web_port>0 && !cs->web && (matches(web_origin) ||
                matches(cfg.web_host+":"+std::to_string(cfg.web_port))));
        if(!origin.empty()) {
            if(origin.size()>1024 || origin.find_first_of("\r\n")!=std::string::npos || origin.find('\0')!=origin.npos)
                return fail(403,"Invalid origin");
            if(!cfg.cors_origin.empty() && icontains_token(cfg.cors_origin,origin)) allow=true;
            if(!admin && !web && path!="/v1/answer_now" && cfg.cors_origin=="*") allow=true;
            if(allow) response_headers="Access-Control-Allow-Origin: "+std::string(origin)+
                "\r\nVary: Origin\r\nAccess-Control-Expose-Headers: X-Request-Id\r\n";
        }
        if(req.method=="OPTIONS") return send_http_response(fd,204,"text/plain","",keep_alive,timeout);
        if(req.method=="GET") {
            if(is({"/health","/api/health"})) return handle_health(fd,keep_alive);
            if(path=="/openapi.json") {
                static const auto document=api::openapi();
                return page(document,"application/json");
            }
            if(path=="/docs") return page(api::docs);
            if(path=="/redoc") return page(api::redoc);
            if(is({"/","/api-monitor","/web","/web/index.html"})) return page(api::console_html(cfg.web_port?actual_port.load():0));
            if(path=="/web/app.js") return page(api::console_js,"application/javascript; charset=utf-8");
            if(path=="/web/style.css") return page(api::console_css,"text/css; charset=utf-8");
        }
        const bool anth=is({"/v1/messages","/v1/messages/count_tokens"});
        if(!check_auth(req)) {
            if(anth) return json_reply(401,anthropic_error("Invalid or missing API key","authentication_error"));
            return fail(401,"Invalid or missing API key","authentication_error","unauthorized");
        }
        if(!allow && (admin || cfg.api_key.empty())) return fail(403,"Origin not permitted","forbidden","origin_forbidden");
        if(starting.load(std::memory_order_acquire))
            return fail(503,"Model loading","server_error","loading");
        if(path.starts_with("/v1/responses/"))
            return fail(404,"Stateless endpoint. Send the complete conversation to POST /v1/responses.","not_found_error","not_found");
        if(path.starts_with("/v1/")) {
            const auto family=std::string_view(path).substr(4,path.find('/',4)-4);
            for(auto key:{"assistants","audio","batches","chatkit","containers","conversations","embeddings","evals",
                          "files","fine-tunes","fine_tuning","images","moderations","organization","realtime","skills",
                          "threads","uploads","vector_stores","videos","webhooks"})
                if(family==key) return fail(501,"Unsupported OpenAI route","unsupported","unsupported_endpoint");
        }
        bool post_only=admin;
        for(auto& op:api::operations) if(!op.input.empty() && op.path==path) post_only=true;
        if(req.method!="POST" && post_only) {
            response_headers+="Allow: POST\r\n";
            return fail(405,"This route requires POST");
        }
        if(req.method=="GET") {
            if(path=="/slots") return json_reply(200,slots());
            if(path=="/props") {
                auto model=query_param(req.query,"model");
                if(!model.empty() && index_of(model)==model_count()) return fail(404,"Model not found");
                return json_reply(200,props(model));
            }
            if(path=="/status" || path=="/v1/status") return json_reply(200,root_status());
            if(path=="/api/extra/version") return json_reply(200,api::object({{"result","KoboldCpp"},{"version","1.122.1-basalt-raw"}}));
            if(path=="/metrics") {
                auto model=query_param(req.query,"model");
                if(!model.empty() && index_of(model)==model_count()) return fail(404,"Model not found");
                auto accept=to_lower_ascii(req.header("accept"));
                if(query_param(req.query,"format")=="prometheus" || accept.find("text/plain")!=std::string::npos ||
                        accept.find("application/openmetrics-text")!=std::string::npos)
                    return page(telemetry.prometheus(current_engine_stats(),in_flight.load()),"text/plain; version=0.0.4; charset=utf-8");
                return handle_metrics(fd,keep_alive);
            }
            if(path=="/api/monitor") return handle_monitor(fd,req,keep_alive);
            if(path=="/api/state/stream") return events(fd,keep_alive,false);
            if(path=="/api/logs"||path=="/api/logs/stream") {
                uint64_t cursor=0,limit=500;
                auto number=[&](std::string_view key,uint64_t& n){
                    auto arg=query_param(req.query,key);
                    if(arg.empty()) return true;
                    auto result=std::from_chars(arg.data(),arg.data()+arg.size(),n);
                    return result.ec==std::errc{} && result.ptr==arg.data()+arg.size();
                };
                if(!number("since",cursor)||!number("after",cursor)||!number("limit",limit)||limit<1||limit>500)
                    return fail(400,"Invalid log cursor or limit");
                if(path=="/api/logs/stream") return events(fd,keep_alive,true,cursor,limit);
                return json_reply(200,read_logs(cursor,limit));
            }
            if(path=="/api/docs/search"||path=="/api/docs/read") {
                int status=200;
                auto data=api_docs(req,status);
                return json_reply(status,data);
            }
            if(path=="/api/salty/config")
                return json_reply(200,api::object({{"version",2},{"model",current_engine_stats().model_alias},{"props",props()},
                    {"port",actual_port.load()},{"web_port",cfg.web_port},{"requires_key",!cfg.api_key.empty()}}));
            if(path=="/v1/models" || path=="/models" || path.starts_with("/v1/models/")) return handle_models(fd,req,keep_alive);
            return fail(404,"Unknown GET endpoint","not_found_error","not_found");
        }
        if(req.method!="POST") return fail(405,"Unsupported method");
        if(cfg.debug) debug("POST "+path.substr(0,128)+" bytes="+std::to_string(req.body.size()));
        if(admin || path=="/v1/answer_now") {
            if(req.body.size()>65536) return fail(413,"Control body exceeds 64 KiB");
            if(!req.body.empty() && !to_lower_ascii(req.header("content-type")).starts_with("application/json"))
                return fail(415,"Controls require application/json");
            J body=J::object();
            if(!req.body.empty() && (!json::parse(req.body,body) || !body.is_object())) return fail(400,"Expected JSON object");
            int status=200;
            if(lifecycle || path=="/v1/answer_now") {
                auto result=lifecycle?control(path,body,status):answer(req,body,status);
                return json_reply(status,result);
            }
            if(path=="/api/monitor/clear") return handle_monitor(fd,req,keep_alive);
            if(path=="/api/pricing" || path=="/api/totals-reset") {
                auto result=path=="/api/pricing"?telemetry.pricing(body):telemetry.reset();
                return json_reply(result.contains("error")?400:200,result);
            }
            if(path=="/v1/trace") return json_reply(200,trace());
            if(path=="/v1/cache/clear") {
                {
                    std::lock_guard lock(gate);
                    if(!changing && !unloaded && backend.clear_prefix_cache) backend.clear_prefix_cache();
                }
                {
                    std::lock_guard lock(encoding_mu);
                    encodings.clear();
                    prepared_bodies.clear();
                }
                return json_reply(200,api::object({{"ok",true},{"status","cleared"}}));
            }
        }
        if(path=="/api/event_logging/batch") return json_reply(200,J::object());
        const bool chat=is({"/v1/chat/completions","/v1/messages","/v1/responses"});
        const bool raw=is({"/v1/completions","/api/v1/generate","/api/extra/generate/stream"});
        Admission admission(*this);
        const bool text=is({"/tokenize","/detokenize","/api/extra/tokencount","/apply-template","/v1/messages/count_tokens"});
        if((chat||raw||text) && !admission.open(req,chat,raw)) {
            if(admission.refusal==404) {
                if(anth) return json_reply(404,anthropic_error("Model not found","not_found_error"));
                return fail(404,"Model not found","not_found_error","model_not_found");
            }
            if(admission.refusal==400) {
                const char* msg="Expected JSON object and a valid model name";
                if(anth) return json_reply(400,anthropic_error(msg,"invalid_request_error"));
                return fail(400,msg);
            }
            if(admission.refusal) {
                const bool full=admission.refusal==429;
                const auto msg=full?"Request queue full":"Model unavailable or request queue timeout";
                if(anth) return json_reply(admission.refusal,anthropic_error(msg,full?"rate_limit_error":"overloaded_error"));
                return fail(admission.refusal,msg,full?"rate_limit_error":"server_error",full?"rate_limit_exceeded":"queue_timeout");
            }
            if(anth) return json_reply(503,anthropic_error("Model paused or unloaded","overloaded_error"));
            return fail(503,"Model paused or unloaded","server_error","paused");
        }
        if(path=="/tokenize" || path=="/api/extra/tokencount") return handle_tokenize(fd,req,keep_alive);
        if(path=="/detokenize") return handle_detokenize(fd,req,keep_alive);
        if(chat || path=="/v1/messages/count_tokens" || path=="/apply-template") {
            std::string err;
            if(!normalize_documents(req.body,profile(),err)) {
                if(anth) return json_reply(400,anthropic_error(err,"invalid_request_error"));
                return fail(400,err);
            }
        }
        if(path=="/apply-template") return handle_apply_template(fd,req,keep_alive);
        if(anth || path=="/v1/chat/completions") return handle_chat_completions(cs,req,keep_alive);
        if(raw) return handle_raw_completions(cs,req,keep_alive);
        if(path=="/v1/responses") return handle_responses_api(cs,req,keep_alive);
        fail(404,"Unknown POST endpoint","not_found_error","not_found");
    }
