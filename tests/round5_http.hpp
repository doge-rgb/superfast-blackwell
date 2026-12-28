// Additional network checks run with the deterministic tokenizer backend.
void check_api_document(const Value& spec) {
    CHECK(spec.get("openapi").as_string()=="3.1.0");
    CHECK(spec.get("servers")[0].get("url").as_string()=="./");
    auto& paths=spec.get("paths");
    std::set<std::string> ids;
    std::set<std::string> expected={
        "/v1/chat/completions","/v1/completions","/v1/messages","/v1/messages/count_tokens",
        "/v1/responses","/tokenize","/detokenize","/api/v1/generate","/api/extra/generate/stream",
        "/api/extra/tokencount","/v1/models","/v1/models/{model}","/health","/metrics","/props",
        "/slots","/status","/v1/status","/v1/load","/v1/unload","/sleep","/wake","/pause",
        "/v1/vram","/v1/trace","/v1/cache/clear","/v1/answer_now","/apply-template"};
    CHECK(paths.size()==expected.size());
    for(auto& [path, ops]:paths.as_object()) {
        CHECK_MSG(expected.erase(path)==1,path);
        for(auto& [method, op]:ops.as_object()) {
            CHECK(method=="get"||method=="post");
            CHECK(op.get("responses").contains("200"));
            CHECK(!op.get("operationId").as_string().empty());
            CHECK(ids.insert(op.get("operationId").as_string()).second);
        }
    }
    CHECK(expected.empty());
    int refs=0;
    auto& schemas=spec.get("components").get("schemas");
    std::function<void(const Value&)> visit=[&](const Value& node) {
        for(auto& [k,v]:node.as_object()) {
            if(k=="$ref") {
                ++refs;
                auto ref=v.as_string();
                CHECK(ref.starts_with("#/components/schemas/"));
                CHECK_MSG(schemas.contains(ref.substr(ref.rfind('/')+1)),ref);
            }
            visit(v);
        }
        for(auto& v:node.as_array()) visit(v);
    };
    visit(spec);
    CHECK(refs>=40);
    CHECK(schemas.get("ContentPart").contains("anyOf"));
    CHECK(schemas.get("ChatMessage").get("properties").get("content").get("oneOf").size()==3);
    CHECK(!schemas.get("ChatRequest").get("properties").get("reasoning_budget_tokens").contains("default"));
}

void exercise_events(int port,const std::string& path) {
    int fd=open_local_socket(port);
    CHECK(fd>=0);
    if(fd<0) return;
    timeval timeout{3,0};
    ::setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
    auto s="GET "+path+" HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(::send(fd,s.data(),s.size(),MSG_NOSIGNAL)==ssize_t(s.size()));
    std::string out;
    while(out.size()<(1u<<18)&&out.find("\n\n")==std::string::npos) {
        char buf[8192];
        auto n=::recv(fd,buf,sizeof(buf),0);
        if(n<=0) break;
        out.append(buf,size_t(n));
    }
    CHECK(out.find("text/event-stream")!=std::string::npos);
    CHECK(out.find("data: {")!=std::string::npos);
    ::close(fd);
}

void test_console_api(int port) {
    auto get=[&](std::string path){return one_shot_http(port,"GET",path);};
    auto post_req=[&](std::string path,std::string data="{}"){return one_shot_http(port,"POST",path,data);};
    auto parsed=[](const RawHttpResponse& r) {
        CHECK_MSG(r.status==200,r.body);
        Value result;
        CHECK(sf::json::parse(r.body,result));
        return result;
    };
    check_api_document(parsed(get("/openapi.json")));
    for(auto path:{"/docs","/redoc"}) {
        auto page=get(path);
        CHECK(page.status==200 && page.body.find("openapi.json")!=std::string::npos);
        CHECK(page.body.find("integrity=\"sha384-")!=std::string::npos);
    }
    for(auto path:{"/","/api-monitor","/web/app.js","/web/style.css","/status","/v1/status",
                   "/api/logs","/api/salty/config","/api/extra/version","/api/docs/search?q=chat","/api/docs/read?path=chat.md"})
        CHECK_MSG(get(path).status==200,path);
    auto matches=parsed(get("/api/docs/search?q=answer%20now")).get("results");
    CHECK(matches[0].get("path").as_string()=="reasoning.md");
    auto guide=parsed(get("/api/docs/read?path=reasoning.md&section=Reasoning%20and%20Answer%20Now"));
    CHECK(guide.get("content").as_string().find("/v1/answer_now")!=std::string::npos);
    CHECK(get("/api/docs/search?q=").status==400);
    CHECK(get("/api/docs/read?path=unknown.md").status==400);
    CHECK(get("/api/docs/read?path=quickstart.md&section=unknown").status==404);
    for(auto path:{"/api/state/stream","/api/logs/stream"}) exercise_events(port,path);
    CHECK(parsed(get("/props")).get("basalt").get("capabilities").size()>=3);
    CHECK(parsed(get("/slots")).size()==32);
    auto met=get("/metrics?format=prometheus");
    CHECK(met.status==200 && met.headers.find("version=0.0.4")!=std::string::npos);
    CHECK(met.body.find("basalt_time_to_first_token_seconds_count")!=std::string::npos);
    CHECK(met.body.find("basalt_draft_tokens_accepted_total")!=std::string::npos);
    CHECK(one_shot_http(port,"GET","/metrics","","Accept: application/openmetrics-text\r\n").body==met.body);
    auto invalid=get("/v1/chat/completions");
    CHECK(invalid.status==405 && invalid.headers.find("Allow: POST")!=std::string::npos);
    for(auto p:{"/v1/audio/transcriptions","/v1/images","/v1/embeddings","/v1/files/42"})
        CHECK(get(p).status==501 && post_req(p).status==501);
    CHECK(get("/v1/responses/resp_absent").status==404);
    CHECK(post_req("/v1/answer_now").status==400);
    CHECK(post_req("/v1/answer_now",R"({"request_id":"missing"})").status==404);
    CHECK(post_req("/v1/answer_now",R"({"session_id":"missing"})").status==404);
    CHECK(one_shot_http(port,"POST","/pause","{}","Origin: https://foreign.invalid\r\n").status==403);
    CHECK(post_req("/pause",R"({"unload":1})").status==400);
    CHECK(post_req("/pause").status==200);
    auto busy=post_req("/v1/chat/completions");
    CHECK(busy.status==503 && busy.headers.find("Retry-After:")!=std::string::npos);
    CHECK(post_req("/wake").status==200);
    for(auto p:{"/sleep","/wake","/unload","/load","/models/unload","/models/load","/v1/unload","/v1/load","/v1/trace"})
        CHECK_MSG(post_req(p).status==200,p);
    CHECK(post_req("/v1/vram",R"({"reserve_mib":-1})").status==400);
    CHECK(parsed(post_req("/v1/vram",R"({"reserve_mib":8192})")).get("reserve_mib").as_int()==8192);
    const std::string raw=R"({"prompt":"hello","max_length":3})";
    CHECK(parsed(post_req("/api/extra/tokencount",raw)).get("value").as_int()>0);
    CHECK(!parsed(post_req("/api/v1/generate",raw)).get("results")[0].get("text").empty());
    CHECK(post_req("/api/extra/generate/stream",raw).body.find("\"token\"")!=std::string::npos);
    const std::string messages=R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":32})";
    CHECK(post_req("/v1/v1/messages/count_tokens",messages).status==200);
    CHECK(post_req("/v1/v1/messages",messages).status==200);
    CHECK(parsed(post_req("/api/pricing",R"({"cost_input_per_million":1.5,"cost_output_per_million":5})"))
        .get("totals").get("cost_usd").as_double()>0);
    CHECK(post_req("/api/totals-reset").status==200);
    CHECK(parsed(get("/metrics")).get("totals").get("requests").as_int()==0);
    CHECK(post_req("/v1/cache/clear").status==200);
    CHECK(post_req("/api/monitor/clear").status==200);
}

void test_live_interrupt(int port,std::atomic<bool>& waiting) {
    RawHttpResponse result;
    std::thread client([&]{
        result=one_shot_http(port,"POST","/v1/chat/completions",
            R"({"messages":[{"role":"user","content":"INTERVENTION_TEST"}],"reasoning_effort":"high","max_tokens":80})",
            "X-Session-Conversations: 1\r\nX-OpenCode-Session-Id: session-z\r\nX-Client-Request-Id: test-z\r\n");
    });
    for(int i=0;i<500 && !waiting;++i) std::this_thread::sleep_for(std::chrono::milliseconds(4));
    CHECK(waiting.load());
    auto signal=one_shot_http(port,"POST","/v1/answer_now",R"({"session_id":"session-z"})");
    CHECK_MSG(signal.status==200,signal.body);
    client.join();
    Value ack,reply;
    CHECK(sf::json::parse(signal.body,ack));
    CHECK(sf::json::parse(result.body,reply));
    CHECK(ack.get("request_id").as_string()==reply.get("id").as_string());
    CHECK(result.headers.find("X-Request-Id: "+reply.get("id").as_string())!=std::string::npos);
    CHECK(one_shot_http(port,"POST","/v1/answer_now",R"({"request_id":"test-z"})").status==409);
}

// Shared telemetry must remain authoritative even when API clients and
// administrators use separate listener ports and the process restarts.
void test_split_and_persistence(const sf::Tokenizer& tok,sf::ServerBackend backend) {
    sf::ServerConfig cfg;
    cfg.port=0;
    cfg.worker_threads=4;
    cfg.api_key="test-only";
    cfg.log_requests=false;
    cfg.cost_in=2;
    cfg.cost_out=5;
    cfg.totals_file="build/totals-http-"+std::to_string(::getpid())+".json";
    std::atomic<int> unloaded=0,reloaded=0;
    backend.unload=[&]{++unloaded;};
    backend.reload=[&](int mib,std::string&){
        ++reloaded;
        CHECK(mib==4096);
        return true;
    };
    std::string error;
    int probe=::socket(AF_INET,SOCK_STREAM,0);
    CHECK(probe>=0);
    if(probe<0) return;
    struct sockaddr_in addr{};
    addr.sin_family=AF_INET;
    addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    CHECK(::bind(probe,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0);
    socklen_t len=sizeof(addr);
    CHECK(::getsockname(probe,reinterpret_cast<sockaddr*>(&addr),&len)==0);
    cfg.web_host="localhost";
    cfg.web_port=ntohs(addr.sin_port);
    ::close(probe);
    const std::string auth="Authorization: Bearer test-only\r\n";
    {
        sf::HttpServer server(cfg,&tok,backend);
        CHECK_MSG(server.start(&error),error);
        int api=server.bound_port();
        auto web=cfg.web_port;
        for(int port:{api,web}) CHECK(one_shot_http(port,"GET","/health").status==200);
        CHECK(one_shot_http(api,"GET","/").status==404);
        CHECK(one_shot_http(web,"GET","/").status==200);
        CHECK(one_shot_http(api,"GET","/api/monitor","",auth).status==404);
        CHECK(one_shot_http(web,"GET","/api/monitor","",auth).status==200);
        CHECK(one_shot_http(api,"POST","/pause","{}",auth).status==404);
        CHECK(one_shot_http(web,"GET","/v1/models","",auth).status==404);
        CHECK(one_shot_http(web,"POST","/pause",R"({"unload":true})",auth).status==200);
        CHECK(unloaded==1);
        CHECK(one_shot_http(web,"POST","/v1/vram",R"({"reserve_mib":4096})",auth).status==200);
        CHECK(one_shot_http(web,"POST","/wake","{}",auth).status==200);
        CHECK(reloaded==1);
        std::string origin="http://127.0.0.1:"+std::to_string(web);
        auto r=one_shot_http(api,"POST","/v1/completions",R"({"prompt":"hello","max_tokens":3})",auth+"Origin: "+origin+"\r\n");
        CHECK(r.status==200);
        CHECK(r.headers.find("Access-Control-Allow-Origin: "+origin)!=std::string::npos);
        server.stop();
    }
    {
        cfg.web_port=0;
        sf::HttpServer restarted(cfg,&tok,backend);
        CHECK_MSG(restarted.start(&error),error);
        auto metrics=one_shot_http(restarted.bound_port(),"GET","/metrics","",auth);
        Value data;
        CHECK(sf::json::parse(metrics.body,data));
        CHECK(data.get("totals").get("requests").as_int()==1);
        CHECK(data.get("totals").get("written").as_int()==3);
        CHECK(data.get("totals").get("cost_usd").as_double()>0);
        restarted.stop();
    }
    CHECK(::unlink(cfg.totals_file.c_str())==0);
}

// Exercise the real HTTP gate with a fake single-resident engine. Deliberately
// park a generation while another request waits to replace its model.
void test_model_lifecycle(const sf::Tokenizer& tok,sf::ServerBackend backend) {
    using namespace std::chrono_literals;
    sf::ServerConfig cfg;
    cfg.port=0;
    cfg.worker_threads=8;
    cfg.lazy=true;
    cfg.debug=true;
    cfg.log_requests=false;
    cfg.health_loading=503;
    cfg.engine_provider="mock";
    cfg.model_cache_mib=8192;
    cfg.models.resize(3);
    cfg.models[0].engine.model_alias="alpha";
    cfg.models[1].engine.model_alias="beta";
    cfg.models[1].engine.max_context=32768;
    cfg.models[1].idle_sleep=.25;
    cfg.models[1].idle_unload=.7;
    cfg.models[2].engine.model_alias="broken";
    std::atomic<int> resident=-1,loads=0,releases=0,reserve=0;
    std::atomic<bool> busy=false,finish=false,allow_load=false;
    backend.unload=[&] {
        CHECK(!busy);
        CHECK(resident.exchange(-1)>=0);
        ++releases;
    };
    backend.load_model=[&](size_t i,int mib,std::string&) {
        CHECK(!busy && resident==-1);
        ++loads;
        if(i==2) return false;
        for(int j=0;j<500 && !allow_load;++j) std::this_thread::sleep_for(5ms);
        resident=int(i);
        reserve=mib;
        return true;
    };
    backend.stats={};
    auto generate=backend.generate;
    backend.generate=[&](const sf::GenerateRequest& request) {
        busy=true;
        for(int i=0;i<500 && !finish;++i) std::this_thread::sleep_for(5ms);
        auto result=generate(request);
        busy=false;
        return result;
    };
    sf::HttpServer server(cfg,&tok,backend);
    CHECK(server.start());
    const auto port=server.bound_port();
    auto get=[&](std::string path) { return one_shot_http(port,"GET",path); };
    auto post=[&](std::string path,std::string body="{}") { return one_shot_http(port,"POST",path,body); };
    auto read=[&](std::string path) {
        Value j;
        auto r=get(path);
        // Poll count varies with the idle timer. Count the final assertion
        // once, but report a malformed intermediate reply immediately.
        if(!sf::json::parse(r.body,j)) CHECK_MSG(false,r.body);
        return j;
    };
    auto until=[&](auto ready) {
        for(int i=0;i<200;++i) {
            if(ready()) return true;
            std::this_thread::sleep_for(10ms);
        }
        return false;
    };
    CHECK(get("/health").status==503);
    CHECK(!read("/health").get("loaded").as_bool());
    CHECK(read("/v1/models").get("data").size()==3);
    CHECK(read("/v1/models/beta").get("context_window").as_int()==32768);
    CHECK(get("/v1/models/missing").status==404);
    CHECK(read("/props?model=beta").get("model_alias").as_string()=="beta");
    CHECK(read("/props").get("runtime").get("engine_provider").as_string()=="mock");
    CHECK(read("/status").get("runtime").get("model_cache_mib").as_int()==8192);
    CHECK(read("/status").get("models").size()==3);
    CHECK(post("/v1/load",R"({"model":"missing"})").status==404);
    CHECK(post("/tokenize",R"({"model":"missing","content":"a"})").status==404);
    CHECK(post("/tokenize",R"({"model":1,"content":"a"})").status==400);
    CHECK(loads==0);
    const auto tokens=R"({"content":"redacted-test-input"})";
    std::barrier start(5);
    std::vector<std::thread> clients;
    for(int i=0;i<4;++i) clients.emplace_back([&] {
        start.arrive_and_wait();
        CHECK(post("/tokenize",tokens).status==200);
    });
    start.arrive_and_wait();
    CHECK(until([&]{ return loads.load()==1; }));
    auto loading=read("/health");
    CHECK(loading.get("loading").as_bool() && !loading.get("loaded").as_bool());
    CHECK(post("/v1/unload").status==409);
    allow_load=true;
    for(auto& client:clients) client.join();
    CHECK(loads==1 && releases==0 && resident==0);
    CHECK(get("/health").status==200);
    std::thread old([&] {
        CHECK(post("/v1/completions",R"({"model":"alpha","prompt":"hi","max_tokens":3})").status==200);
    });
    CHECK(until([&]{ return busy.load(); }));
    std::thread transfer([&] {
        CHECK(post("/v1/load",R"({"model":"beta"})").status==200);
    });
    CHECK(until([&]{ return read("/metrics").get("live").get("queued").as_int()>0; }));
    CHECK(releases==0 && resident==0);
    CHECK(post("/sleep").status==409);
    finish=true;
    old.join();
    transfer.join();
    CHECK(resident==1 && releases==1 && loads==2);
    CHECK(read("/status").get("models")[1].get("loaded").as_bool());
    CHECK(until([&]{ return read("/status").get("is_sleeping").as_bool(); }));
    CHECK(releases==2 && resident==-1);
    CHECK(until([&]{ return read("/status").get("status").as_string()=="unloaded"; }));
    CHECK(releases==2 && loads==2);
    CHECK(post("/tokenize",tokens).status==200);
    CHECK(loads==3 && resident==1);
    CHECK(post("/v1/completions",R"({"model":"alpha","prompt":"hi","max_tokens":2})").status==200);
    CHECK(resident==0 && read("/status").get("model").as_string()=="alpha");
    CHECK(post("/v1/vram",R"({"reserve_mib":128})").status==200);
    CHECK(reserve==128);
    CHECK(post("/models/load",R"({"model":"broken"})").status==503);
    CHECK(resident==0 && reserve==128 && get("/health").status==200);
    CHECK(post("/pause",R"({"unload":true})").status==200);
    CHECK(post("/tokenize",tokens).status==503);
    CHECK(resident==-1);
    CHECK(post("/wake").status==200);
    CHECK(resident==0);
    auto logs=get("/api/logs").body;
    CHECK(logs.find("debug POST /tokenize")!=std::string::npos);
    CHECK(logs.find("debug model=alpha")!=std::string::npos);
    CHECK(logs.find("redacted-test-input")==std::string::npos);
    server.stop();
}

// The listener must serve health checks before the first Engine::load returns.
// Mirror that interval without timing assumptions or a GPU dependency.
void test_admission_limits(const sf::Tokenizer&,sf::ServerBackend);
void test_startup_control(const sf::Tokenizer& tok,const sf::ServerBackend& backend) {
    test_admission_limits(tok,backend);
    test_model_lifecycle(tok,backend);
    for(int loading:{200,503}) {
        sf::ServerConfig cfg;
        cfg.port=0;
        cfg.health_loading=loading;
        cfg.worker_threads=4;
        cfg.api_key="test-only";
        sf::HttpServer waiting(cfg);
        std::string error;
        CHECK_MSG(waiting.start(&error),error);
        int port=waiting.bound_port();
        const std::string auth="Authorization: Bearer test-only\r\n";
        for(auto path:{"/health","/api/health"}) {
            auto response=one_shot_http(port,"GET",path);
            Value info;
            CHECK(response.status==loading);
            CHECK(sf::json::parse(response.body,info));
            CHECK(info.get("loading").as_bool());
            CHECK(info.get("loaded").is_bool() && !info.get("loaded").as_bool());
            CHECK(info.get("status").as_string()=="loading");
            if(loading==503) CHECK(response.headers.find("Retry-After:")!=std::string::npos);
        }
        CHECK(one_shot_http(port,"GET","/openapi.json").status==200);
        CHECK(one_shot_http(port,"POST","/v1/unload","{}",auth).status==503);
        CHECK(one_shot_http(port,"POST","/tokenize",R"({"content":"x"})",auth).status==503);
        CHECK(one_shot_http(port,"POST","/v1/chat/completions","{}",auth).status==503);
        CHECK(one_shot_http(port,"GET","/metrics").status==401);
        std::barrier start(5);
        std::vector<std::thread> clients;
        for(int i=0;i<4;++i) clients.emplace_back([&] {
            start.arrive_and_wait();
            for(int j=0;j<10;++j) {
                auto response=one_shot_http(port,"GET","/health");
                Value info;
                CHECK(sf::json::parse(response.body,info));
                CHECK(info.get("loading").as_bool()!=info.get("loaded").as_bool());
                CHECK(response.status==(info.get("loaded").as_bool()?200:loading));
            }
        });
        start.arrive_and_wait();
        CHECK(waiting.publish(tok,backend));
        for(auto& client:clients) client.join();
        CHECK(!waiting.publish(tok,backend));
        CHECK(one_shot_http(port,"POST","/tokenize",R"({"content":"x"})",auth).status==200);
        waiting.stop();
    }
    sf::ServerConfig cfg;
    cfg.port=0;
    cfg.worker_threads=4;
    sf::HttpServer aborted(cfg);
    CHECK(aborted.start());
    aborted.stop();
    CHECK(!aborted.publish(tok,backend));
}

void test_admission_limits(const sf::Tokenizer& tok,sf::ServerBackend backend) {
    sf::ServerConfig cfg;
    cfg.port=0;
    cfg.worker_threads=8;
    cfg.max_queue=1;
    cfg.queue_timeout=.4;
    cfg.max_body_bytes=1024;
    cfg.allowed_hosts={"test-frontend.invalid"};
    cfg.session_headers={"x-sf-flow"};
    cfg.request_lines=true;
    cfg.log_requests=false;
    backend.max_running=1;
    auto generate=backend.generate;
    std::atomic<bool> started=false,release=false;
    backend.generate=[&](const sf::GenerateRequest& r) {
        CHECK(r.session_id=="flow");
        started=true;
        for(int i=0;i<500 && !release;++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return generate(r);
    };
    std::string error;
    sf::HttpServer srv(cfg,&tok,backend);
    CHECK_MSG(srv.start(&error),error);
    const auto port=srv.bound_port();
    auto host_status=[&](const std::string& host){
        const int fd=open_local_socket(port);
        auto request="GET /health HTTP/1.1\r\nHost: "+host+"\r\nConnection: close\r\n\r\n";
        CHECK(::send(fd,request.data(),request.size(),MSG_NOSIGNAL)==ssize_t(request.size()));
        char line[64]={};
        CHECK(::recv(fd,line,12,MSG_WAITALL)==12);
        ::close(fd);
        return std::atoi(line+9);
    };
    CHECK(host_status("test-frontend.invalid:80")==200);
    CHECK(host_status("another.invalid")==403);
    CHECK(one_shot_http(port,"POST","/tokenize",std::string(1200,'x')).status==413);
    auto run=[&]{
        return one_shot_http(port,"POST","/v1/completions",R"({"prompt":"hello","max_tokens":2})",
            "X-Session-Conversations: 1\r\nX-SF-Flow: flow\r\nX-OpenCode-Session-Id: fallback\r\n");
    };
    std::thread first([&]{CHECK(run().status==200);});
    for(int i=0;i<400 && !started;++i) std::this_thread::sleep_for(std::chrono::milliseconds(4));
    CHECK(started.load());
    RawHttpResponse a,b;
    std::thread queued([&]{a=run();});
    b=run();
    queued.join();
    release=true;
    first.join();
    if(a.status==429) std::swap(a,b);
    CHECK(a.status==503 && a.body.find("queue_timeout")!=std::string::npos);
    CHECK(b.status==429 && b.headers.find("Retry-After:")!=std::string::npos);
    CHECK(run().status==200);
    srv.stop();
}
