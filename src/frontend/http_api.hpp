#pragma once
#include "json.hpp"
#include <string>
#include <string_view>

namespace sf::api {
using J = json::Value;
inline J object(std::initializer_list<J::Member> fields) { return J::Object(fields); }
inline J list(std::initializer_list<J> items) { return J::Array(items); }

// Canonical Basalt 0.10 public API. Alias spellings are normalized by the router.
struct Operation { std::string_view path, name, input, output, summary; };
inline constexpr Operation operations[] = {
    {"/v1/chat/completions","chat","ChatRequest","ChatCompletion","Generate an OpenAI chat completion"},
    {"/v1/completions","complete","CompletionRequest","Completion","Complete raw text or infill a suffix"},
    {"/v1/messages","messages","MessagesRequest","Message","Generate an Anthropic message"},
    {"/v1/messages/count_tokens","countMessages","CountTokensRequest","Count","Count a rendered Anthropic prompt"},
    {"/v1/responses","respond","ResponsesRequest","Response","Generate an OpenAI response"},
    {"/tokenize","tokenize","TokenizeRequest","Tokens","Encode text"},
    {"/detokenize","detokenize","Tokens","Text","Decode token IDs"},
    {"/apply-template","render","ChatRequest","Text","Render messages without generating"},
    {"/api/v1/generate","kobold","KoboldRequest","Results","Complete a KoboldCpp prompt"},
    {"/api/extra/generate/stream","koboldStream","KoboldRequest","Results","Stream KoboldCpp tokens"},
    {"/api/extra/tokencount","koboldCount","Prompt","Count","Count raw prompt tokens"},
    {"/v1/models","models","","Models","List models"},
    {"/v1/models/{model}","model","","Model","Look up one model"},
    {"/health","health","","Status","Inspect server readiness"},
    {"/metrics","metrics","","Metrics","Get counters or request Prometheus text"},
    {"/props","properties","","Properties","Read server capabilities and defaults"},
    {"/slots","slots","","Slots","Inspect running slots"},
    {"/status","status","","Status","Read current request status"},
    {"/v1/status","modelStatus","","Status","Read model and memory status"},
    {"/v1/load","load","Control","Status","Load model weights"},
    {"/v1/unload","unload","Control","Status","Release model memory"},
    {"/sleep","sleep","Control","Status","Sleep until explicitly woken"},
    {"/wake","wake","Control","Status","Wake or resume serving"},
    {"/pause","pause","Pause","Status","Stop admission and optionally unload after draining"},
    {"/v1/vram","reserve","Reserve","Status","Set free memory reserve in MiB"},
    {"/v1/trace","trace","Control","Trace","Read recent request transitions and decode steps"},
    {"/v1/cache/clear","clearCache","Control","Status","Clear cached prefixes"},
    {"/v1/answer_now","answerNow","AnswerNow","Status","Ask a running request to finish thinking"}
};

inline J ref(std::string_view key) {
    return object({{"$ref", "#/components/schemas/"+std::string(key)}});
}
inline J type(std::string_view name) { return object({{"type",name}}); }
inline J items(J element) { return object({{"type","array"},{"items",element}}); }
inline J record(J fields, J required=J::array()) {
    return object({{"type","object"},{"properties",fields},{"required",required}});
}
inline J schemas() {
    J s=J::object();
    auto str=type("string"), num=type("number"), flag=type("boolean"), integer=type("integer"), obj=type("object");
    auto text=record(object({{"type",str},{"text",str}}),list({"type","text"}));
    s.set("TextPart",text);
    s.set("ContentPart",object({{"anyOf",list({text,record(object({{"type",str},{"image_url",obj},{"file",obj},
        {"source",obj},{"data",str}}),list({"type"}))})}}));
    auto content=object({{"oneOf",list({str,items(ref("ContentPart")),type("null")})}});
    auto fn=record(object({{"name",str},{"description",str},{"parameters",obj},{"strict",flag}}),list({"name"}));
    s.set("ChatTool",object({{"anyOf",list({record(object({{"type",str},{"function",fn}}),list({"type","function"})),fn})}}));
    s.set("ChatMessage",record(object({{"role",str},{"content",content},{"tool_calls",items(obj)},{"tool_call_id",str},
                                        {"reasoning_content",str}}),list({"role"})));
    J fields=object({{"model",str},{"stream",flag},{"stream_options",obj},{"max_tokens",integer},
        {"temperature",num},{"top_p",num},{"top_k",integer},{"min_p",num},{"seed",integer},
        {"stop",object({{"oneOf",list({str,items(str)})}})},{"frequency_penalty",num},{"repeat_penalty",num},
        {"presence_penalty",num},{"logit_bias",obj},{"logprobs",flag},{"top_logprobs",integer},
        {"response_format",obj},{"grammar",str},{"reasoning_effort",str},{"reasoning_budget_tokens",integer},
        {"thinking_temperature",num},{"session_id",str}});
    auto chat=fields;
    chat.set("messages",items(ref("ChatMessage")));
    chat.set("tools",items(ref("ChatTool")));
    chat.set("tool_choice",object({{"oneOf",list({str,obj})}}));
    s.set("ChatRequest",record(chat,list({"messages"})));
    chat.set("tools",items(obj));
    chat.set("system",content);
    chat.set("thinking",obj);
    chat.set("output_config",obj);
    s.set("MessagesRequest",record(chat,list({"model","messages","max_tokens"})));
    s.set("CountTokensRequest",record(chat,list({"model","messages"})));
    auto response=fields;
    response.set("input",object({{"oneOf",list({str,items(obj)})}}));
    response.set("max_output_tokens",integer);
    response.set("reasoning",obj);
    response.set("instructions",str);
    response.set("tools",items(obj));
    s.set("ResponsesRequest",record(response,list({"input"})));
    auto prompt=object({{"oneOf",list({str,object({{"type","array"},{"items",str},{"minItems",1},{"maxItems",1}}),items(integer)})}});
    fields.set("prompt",prompt);
    fields.set("suffix",str);
    fields.set("echo",flag);
    s.set("CompletionRequest",record(fields,list({"prompt"})));
    fields.set("max_length",integer);
    fields.set("stop_sequence",items(str));
    s.set("KoboldRequest",record(fields,list({"prompt"})));
    s.set("TokenizeRequest",record(object({{"content",str},{"parse_special",flag}}),list({"content"})));
    s.set("Tokens",record(object({{"tokens",items(integer)},{"count",integer}}),list({"tokens"})));
    s.set("Text",record(object({{"content",str},{"prompt",str}})));
    s.set("Prompt",record(object({{"prompt",str}}),list({"prompt"})));
    s.set("Count",record(object({{"input_tokens",integer},{"value",integer}})));
    s.set("Control",record(object({{"model",str}})));
    s.set("Pause",record(object({{"unload",flag}})));
    s.set("AnswerNow",record(object({{"request_id",str},{"session_id",str}})));
    s.set("Reserve",record(object({{"reserve_mib",object({{"type",list({"integer","null"})},{"minimum",0}})}})));
    s.set("Slots",items(record(object({{"id",integer},{"is_processing",flag},{"request_id",str}}))));
    s.set("Status",record(object({{"model",str},{"status",str},{"loaded",flag},{"paused",flag}})));
    s.set("Metrics",record(object({{"hardware",obj},{"engine",obj},{"totals",obj},{"history",obj},{"live",obj}})));
    s.set("Properties",record(object({{"default_generation_settings",obj},{"total_slots",integer},{"modalities",obj}})));
    s.set("Model",record(object({{"id",str},{"object",str},{"reasoning",obj},{"context_window",integer}})));
    s.set("Models",record(object({{"object",str},{"data",items(ref("Model"))}})));
    s.set("Trace",record(object({{"events",items(obj)}})));
    s.set("Error",record(object({{"error",record(object({{"type",str},{"message",str},{"code",str}}))}})));
    auto result=record(object({{"id",str},{"model",str},{"choices",items(obj)},{"usage",obj},{"timings",obj}}));
    s.set("ChatCompletion",result);
    s.set("Completion",result);
    s.set("Message",record(object({{"id",str},{"role",str},{"content",items(obj)},{"usage",obj}})));
    s.set("Response",record(object({{"id",str},{"model",str},{"output",items(obj)},{"usage",obj}})));
    s.set("Results",record(object({{"results",items(record(object({{"text",str}})))}})));
    return s;
}

inline std::string openapi() {
    auto paths=J::object();
    for (auto [path,name,in,out,summary]: operations) {
        auto content=object({{"application/json",object({{"schema",ref(out)}})}});
        if(name=="metrics") content.set("text/plain",object({{"schema",type("string")}}));
        if(name=="koboldStream" || name=="chat" || name=="complete" || name=="respond" || name=="messages")
            content.set("text/event-stream",object({{"schema",type("string")}}));
        auto ok=object({{"description","Success"},{"content",content}});
        auto err=object({{"description","Request failed"},{"content",object({
            {"application/json",object({{"schema",ref("Error")}})}})}});
        auto op=object({{"operationId",name},{"summary",summary},{"responses",object({{"200",ok},{"default",err}})}});
        if (!in.empty()) op.set("requestBody",object({{"required",true},{"content",object({
            {"application/json",object({{"schema",ref(in)}})}})}}));
        if(name=="health") op.set("security",J::array());
        if(name=="model") op.set("parameters",list({object({{"name","model"},{"in","path"},{"required",true},{"schema",type("string")}})}));
        if(name=="metrics") op.set("parameters",list({object({{"name","format"},{"in","query"},{"schema",type("string")}})}));
        paths.set(path,object({{in.empty()?"get":"post",op}}));
    }
    auto bearer=object({{"type","http"},{"scheme","bearer"}});
    auto key=object({{"type","apiKey"},{"in","header"},{"name","x-api-key"}});
    auto comps=object({{"schemas",schemas()},{"securitySchemes",object({{"bearer",bearer},{"apiKey",key}})}});
    return object({{"openapi","3.1.0"},{"info",object({{"title","Superfast Blackwell"},{"version","0.10.0"}})},
        {"servers",list({object({{"url","./"}})})},{"paths",paths},{"components",comps},
        {"security",list({object({{"bearer",J::array()}}),object({{"apiKey",J::array()}})})}}).dump();
}

// Pinned unpkg artifacts and SRI digests match the Basalt 0.10 documentation clients.
inline constexpr std::string_view docs = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Superfast · API explorer</title>
<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css" integrity="sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc" crossorigin="anonymous"></head>
<body><div id="swagger"></div><script src="https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js" integrity="sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+" crossorigin="anonymous"></script>
<script>SwaggerUIBundle({url:'./openapi.json',dom_id:'#swagger',validatorUrl:null})</script></body></html>)HTML";
inline constexpr std::string_view redoc = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Superfast · API reference</title></head>
<body><redoc spec-url="./openapi.json"></redoc><script src="https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js" integrity="sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5" crossorigin="anonymous"></script></body></html>)HTML";
} // namespace sf::api
