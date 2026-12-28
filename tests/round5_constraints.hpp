#pragma once
#include "../src/frontend/sampling.hpp"
#include "../src/frontend/documents.hpp"

inline std::string office_fixture(const std::map<std::string,std::string>& parts) {
    std::string file,central;
    auto little=[](unsigned v,int bytes=2) {
        std::string s;
        for (int i=0;i<bytes;i++) s+=char(v>>(8*i));
        return s;
    };
    for (auto& [name,data]:parts) {
        auto off=file.size();
        uLongf size=compressBound(data.size());
        std::string packed(size,'\0');
        int status=compress(reinterpret_cast<Bytef*>(packed.data()),&size,
                    reinterpret_cast<const Bytef*>(data.data()),data.size());
        CHECK(status==Z_OK);
        packed=packed.substr(2,size-6);
        auto crc=crc32(0,reinterpret_cast<const Bytef*>(data.data()),data.size());
        auto record=little(20)+little(0)+little(8)+little(0,4)+little(crc,4)+little(packed.size(),4)+
                    little(data.size(),4)+little(name.size())+little(0);
        file+="PK\003\004"+record+name+packed;
        central+="PK\001\002"+little(20)+record+std::string(10,'\0')+little(off,4)+name;
    }
    return file+central+"PK\005\006"+little(0,4)+little(parts.size())+little(parts.size())+
           little(central.size(),4)+little(file.size(),4)+little(0);
}

inline void test_round5_constraints(const sf::Tokenizer& tok) {
    using sf::json::Value;
    using sf::grammar::Machine;
    auto bad=[](auto fn) {
        try { fn(); return false; } catch (const std::exception&) { return true; }
    };
    Machine g;
    g.gbnf(R"(root ::= word "-" [0-9]{2,4}
word ::= ("yes" | "no") "!"?)");
    CHECK(g.accepts("yes!-1234") && g.accepts("no-11"));
    CHECK(!g.accepts("yes-1") && !g.accepts("no-33333"));
    CHECK(bad([]{Machine{}.gbnf("root ::= missing");}));
    CHECK(bad([]{Machine{}.gbnf("root ::= root");}));
    CHECK(bad([]{Machine{}.gbnf("root ::= [9-0]");}));
    Machine schema;
    Value s;
    CHECK(sf::json::parse(R"({"type":"object","properties":{"country":{"enum":["日本","CN"]},"rank":{"type":"integer","minimum":-11,"maximum":35},"x":{"type":"array","items":{"type":"boolean"},"minItems":1,"maxItems":2}},"required":["country","rank"],"additionalProperties":false})",s));
    schema.schema(s);
    CHECK(schema.accepts(R"({"country":"CN","rank":-11})"));
    CHECK(schema.accepts(R"({"country":"日本", "rank":35,"x":[true, false]})"));
    CHECK(!schema.accepts(R"({"country":"JP","rank":0})"));
    CHECK(!schema.accepts(R"({"country":"CN","rank":36})"));
    CHECK(!schema.accepts(R"({"country":"CN","rank":0,"x":[]})"));
    CHECK(!schema.accepts(R"({"country":"CN","rank":0,"extra":10})"));
    auto ids=tok.encode(R"({"country":"日本","rank":-5})");
    int cursor=schema.initial();
    std::vector<float> logits(sf::kQwen4VocabSize,0);
    for (auto id:ids) {
        std::fill(logits.begin(),logits.end(),0);
        CHECK(schema.mask(tok,cursor,logits));
        CHECK(std::isfinite(logits[id]) && !std::isfinite(logits[sf::kImEndId]));
        cursor=schema.consume(cursor,tok.token_bytes(id));
    }
    CHECK(schema.accepting(cursor));
    std::fill(logits.begin(),logits.end(),0);
    CHECK(schema.mask(tok,cursor,logits) && std::isfinite(logits[sf::kImEndId]));
    CHECK(std::count_if(logits.begin(),logits.end(),[](float x){return std::isfinite(x);})==2);
    Machine tools;
    Value t;
    CHECK(sf::json::parse(R"([{"function":{"name":"weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string","enum":["Tokyo","Osaka"]}},"required":["city"]}}}])",t));
    tools.tools(t);
    CHECK(tools.accepts("<tool_call>\n<function=weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"));
    CHECK(!tools.accepts("<tool_call>\n<function=weather>\n</function>\n</tool_call>"));
    sf::FormattedPrompt fmt;
    fmt.thinking_enabled=true;
    Value opts;
    CHECK(sf::json::parse(R"({"logit_bias":{"345":-100,"87":99},"thinking_temperature":0.7,"thinking_loop_tokens":3})",opts));
    sf::SamplingParams sampler;
    sf::sampling::Guard guard;
    std::string error;
    CHECK(sf::sampling::configure(sampler,guard,opts,&fmt,tok,24,error));
    std::fill(logits.begin(),logits.end(),0);
    float temperature=0;
    CHECK(sampler.transform && sampler.transform(logits,{},{},temperature,0));
    CHECK(!std::isfinite(logits[345]) && logits[87]==99 && temperature==0.7f);
    temperature=0;
    CHECK(sampler.transform(logits,{},{sf::kThinkCloseId},temperature,0) && temperature==0);
    CHECK(guard({87,87,87},24)==sf::kThinkCloseId);
    CHECK(sf::json::parse(R"({"xtc_probability":1,"xtc_threshold":0.2,"dynatemp_min":0.2,"dynatemp_max":0.8,"smoothing_factor":0.4,"dry_multiplier":2})",opts));
    sampler.top_k=3;
    CHECK(sf::sampling::configure(sampler,guard,opts,nullptr,tok,24,error));
    std::fill(logits.begin(),logits.end(),-INFINITY);
    logits[0]=1.2f; logits[1]=1.1f; logits[2]=0;
    CHECK(sampler.transform(logits,{},{},temperature,1));
    CHECK(!std::isfinite(logits[0]) && logits[1]==0 && logits[2]<0);
    {
        // Selection index 1 has surprisal closest to the entropy here. A
        // prefix-only implementation of typical would incorrectly keep 0.
        auto select=[&](std::string_view cfg,std::initializer_list<float> mass) {
            Value body;
            CHECK(sf::json::parse(cfg,body));
            body.set("temperature",1);
            body.set("top_k",int(mass.size()));
            auto settings=sf::sampling::options(body,"{}");
            auto sp=sf::sampling::parse_sampling_params(settings,false);
            CHECK(sf::sampling::configure(sp,guard,settings,nullptr,tok,24,error));
            std::vector<float> scores;
            for (auto p:mass) scores.push_back(std::log(p));
            scores.push_back(-80.f);
            float temp=sp.temperature;
            CHECK(sp.transform && sp.transform(scores,{},{},temp,123));
            unsigned kept=0;
            for (unsigned i=0;i<scores.size();++i)
                if (std::isfinite(scores[i])) kept|=1u<<i;
            return kept;
        };
        CHECK(select(R"({"typical":0.1})",{.48,.32,.15,.05})==2);
        CHECK(select(R"({"top_a":1})",{.48,.32,.15,.05})==3);
        CHECK(select(R"({"tfs":0.5})",{.48,.32,.15,.05})==1);
        CHECK(select(R"({"tfs":0.1})",{.25,.25,.25,.25})==15);
        CHECK(select(R"({"typical":0.4})",{.25,.25,.25,.25})==3);
        CHECK(select(R"({"tfs":0.1,"typical":0.4,"top_a":1})",{1})==1);
        CHECK(select(R"({"top_a":1,"typical":0.3})",{.48,.32,.15,.05})==1);
        constexpr auto off=R"({"_more_samplers":false,"_gbnf_grammar":false,"_grammar":false})";
        auto validate=[&](std::string_view req,std::string_view defaults="{}") {
            Value body;
            CHECK(sf::json::parse(req,body));
            auto settings=sf::sampling::options(body,defaults);
            auto sp=sf::sampling::parse_sampling_params(settings,true);
            bool ok=sf::sampling::configure(sp,guard,settings,nullptr,tok,24,error);
            return ok?(sp.transform?1:0):-1;
        };
        CHECK(validate(R"({"temperature":0})")==0);
        CHECK(validate(R"({"temperature":0.8,"tfs":1,"typical":0,"top_a":0})",off)==0);
        CHECK(validate(R"({"tfs":-1})")==-1);
        CHECK(validate(R"({"top_a":1.01})")==-1);
        CHECK(validate(R"({"typical":true})")==-1);
        CHECK(validate(R"({"tfs":0.1,"top_k":65})")==-1);
        CHECK(validate(R"({"top_a":0.1,"top_k":0})")==-1);
        CHECK(validate(R"({"typical":0.1,"_more_samplers":true})",off)==-1);
        CHECK(validate(R"({"smoothing_factor":0.1})",off)==-1);
        CHECK(validate(R"({"xtc_probability":0.1})",off)==-1);
        CHECK(validate(R"({"dynatemp_min":0.1,"dynatemp_max":1.2})",off)==-1);
        CHECK(validate(R"({"grammar":"root ::= [a-z]","_gbnf_grammar":true})",off)==-1);
        CHECK(validate(R"({"grammar_schema":{}})",off)==-1);
        CHECK(validate(R"({"grammar_schema":"{}"})")==1);
        CHECK(validate(R"({"response_format":{"type":"json_object"},"_grammar":true})",off)==-1);
        CHECK(validate(R"({"response_format":{"type":"json_schema","json_schema":{"name":"s","strict":true,"schema":{"type":"object"}}}})",off)==1);
        CHECK(validate(R"({"_grammar":false,"response_format":{"type":"json_object"}})")==1);
    }
    CHECK(sf::document_text("hello\r\nworld","x.txt","")=="hello\nworld");
    {
        sf::ServerConfig cfg;
        cfg.image_remote_only=true;
        std::string body=R"({"messages":[{"role":"user","content":[{"type":"file","file":{"filename":"note.txt","file_data":"data:text/plain;base64,aGVsbG8="}}]}]})";
        CHECK(sf::normalize_documents(body,cfg,error) && body.find("hello")!=std::string::npos);
        body=R"({"input":[{"type":"message","content":[{"type":"input_file","file_url":"https://example.invalid/test"}]}]})";
        CHECK(!sf::normalize_documents(body,cfg,error));
        body=R"({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","data":"AAAA"}}]}]})";
        CHECK(!sf::normalize_documents(body,cfg,error));
        body=R"({"messages":[{"role":"assistant","content":[{"type":"tool_use","input":{"type":"file","name":"foo"}}]}]})";
        CHECK(sf::normalize_documents(body,cfg,error));
    }
    CHECK(sf::doc::unbase64("aG\n Vsb G8=")=="hello");
    CHECK(bad([]{sf::doc::unbase64("====");}));
    CHECK(bad([]{sf::doc::unbase64("aGV!sbG8=");}));
    auto docx=office_fixture({{"word/document.xml","<w:document><w:p><w:t>東京 &amp; London</w:t></w:p></w:document>"}});
    CHECK(sf::document_text(docx,"a.docx","")=="東京 & London");
    docx[docx.size()/3]^=1;
    CHECK(bad([&]{ sf::document_text(docx,"bad.docx",""); }));
    auto pptx=office_fixture({{"ppt/presentation.xml","<p:presentation><p:sldId r:id='1'/></p:presentation>"},
                             {"ppt/slides/slide1.xml","<a:p><a:t>World</a:t></a:p>"}});
    CHECK(sf::document_text(pptx,"x.pptx","")=="[slide 1]\nWorld");
    auto sheet=office_fixture({{"xl/workbook.xml","<workbook><sheet name='Store'/></workbook>"},
                               {"xl/sharedStrings.xml","<sst><si><t>Apples</t></si></sst>"},
                               {"xl/worksheets/sheet1.xml","<row><c t='s'><v>0</v></c><c><v>5</v></c></row>"}});
    CHECK(sf::document_text(sheet,"x.xlsx","")=="[sheet Store]\nApples | 5");
    std::string ops="BT /F1 14 Tf <0102> Tj T* [(ab) -210 (cd)] TJ ET";
    uLongf size=compressBound(ops.size());
    std::string compressed(size,'\0');
    CHECK(compress(reinterpret_cast<Bytef*>(compressed.data()),&size,
         reinterpret_cast<const Bytef*>(ops.data()),ops.size())==Z_OK);
    compressed.resize(size);
    std::string pdf="%PDF-1.5\n1 0 obj <</Type/Page/Contents 2 0 R/Resources<</Font<</F1 3 0 R>>>>>> endobj\n"
                    "2 0 obj <</Filter/FlateDecode>>stream\n"+compressed+"\nendstream\nendobj\n"
                    "3 0 obj <</ToUnicode 4 0 R>>endobj\n4 0 obj <<>>stream\n"
                    "1 beginbfchar <01> <6771> endbfchar\n1 beginbfrange <02> <03> <4eac> endbfrange\n"
                    "endstream\nendobj\n%%EOF";
    CHECK(sf::document_text(pdf,"x.pdf","")=="[page 1]\n東京\nab cd");
}
