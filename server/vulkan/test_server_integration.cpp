// Exercise real HttpServer setup/parser/rendering without a listener, model,
// service or device. Only ModelBackend is a CPU synthetic implementation.
#include "server_config.h"
#include "engine/luce_engine.h"
#include "gguf.h"
#include <cstdlib>
#include <iostream>
#include <sys/socket.h>
#include <unistd.h>
using namespace luce::common;
static void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
    std::cout << "PASS " << why << '\n';
}
namespace luce::common {
struct HttpServerTestAccess {
    static void off(HttpServer & s) {
        check(s.config_.shared_prefix == SharedPrefixMode::off && !s.shared_prefixes_.on(), "shared prefix remains off through real constructor");
        check(!s.shared_prefix_pins_ && s.prefix_cache_.disabled(), "no pins and no prefix slots");
        const std::vector<int32_t> prompt(1024,0);
        s.shared_prefixes_.remember(prompt,{512});
        check(s.shared_prefixes_.ring().empty() && s.shared_prefixes_.cut(prompt,{512}) == 0 &&
              !s.shared_prefixes_.prefers_head({512},true), "off does not learn, cut or prefer a head");
        check(!s.config_.pflash && s.config_.pflash_drafter_path.empty() && !s.drafter_tokenizer_, "ordinary startup has no drafter");
    }
    static bool parse(HttpServer & s, int fd, const json & body, ParsedRequest & r) {
        return s.parse_common_request_fields(fd,body,r);
    }
    static bool render(HttpServer & s, int fd, ParsedRequest & r) {
        ChatMessage message; message.role="user"; message.content="x";
        return s.render_and_tokenize_request(fd,{message},r);
    }
    static bool context(HttpServer & s, int fd, ParsedRequest & r) { return s.validate_request_context(fd,r); }
};
}
struct SyntheticBackend : ModelBackend {
    void print_ready_banner() const override {}
    bool park(ParkTarget) override { return false; }
    bool unpark(ParkTarget) override { return true; }
    bool is_target_parked() const override { return false; }
    GenerateResult generate_impl(const GenerateRequest &,const DaemonIO &) override { throw std::runtime_error("unexpected inference"); }
    bool snapshot_save(int) override { return false; }
    void snapshot_free(int) override {}
    bool snapshot_used(int) const override { return false; }
    int snapshot_cur_pos(int) const override { return 0; }
    GenerateResult restore_and_generate_impl(int,const GenerateRequest &,const DaemonIO &) override { throw std::runtime_error("unexpected inference"); }
    bool handle_compress(const std::string &,const DaemonIO &) override { return false; }
    void free_drafter() override {}
    void shutdown() override {}
};
int main(int argc,char ** argv) {
    try {
        if (argc != 2) return 2;
        const std::string path=std::string(argv[1])+"/tokenizer-only.gguf";
        auto * g=gguf_init_empty();
        const char * tokens[]={"x","<bos>","<eos>"}; const uint32_t types[]={1,3,3};
        gguf_set_arr_str(g,"tokenizer.ggml.tokens",tokens,3);
        gguf_set_arr_data(g,"tokenizer.ggml.token_type",GGUF_TYPE_UINT32,types,3);
        gguf_set_val_str(g,"tokenizer.ggml.model","gpt2");
        gguf_set_val_str(g,"tokenizer.ggml.pre","qwen35");
        gguf_set_val_u32(g,"tokenizer.ggml.bos_token_id",1); gguf_set_val_u32(g,"tokenizer.ggml.eos_token_id",2);
        check(gguf_write_to_file(g,path.c_str(),true),"write synthetic tokenizer metadata (no weights)"); gguf_free(g);
        Tokenizer tokenizer; check(tokenizer.load_from_gguf(path.c_str()),"load synthetic vocabulary only");
        int sockets[2]; check(socketpair(AF_UNIX,SOCK_STREAM,0,sockets)==0,"local socketpair for parser error responses");
        for (const char * arch : {"lfm2moe","qwen2"}) for (const char * ppp : {"0","1"}) {
            setenv("LUCE_PPP",ppp,1);
            const bool lfm=std::string(arch)=="lfm2moe";
            for (bool has_bos : {false,true}) {
                auto cfg=vulkan_server_config(path,arch,18080,4096,256,{has_bos?"{{ bos_token }}x":"x","synthetic"});
                check(cfg.host=="127.0.0.1" && cfg.sampler_defaults.temperature==0 && cfg.max_tokens==1024,"launcher defaults preserved");
                luce::engine::LuceEngine engine(std::make_unique<SyntheticBackend>());
                HttpServer server(engine,tokenizer,cfg); server.set_chat_format(chat_format_for_arch(arch));
                HttpServerTestAccess::off(server);
                ParsedRequest req;
                check(HttpServerTestAccess::parse(server,sockets[0],{{"tools",json::array()},{"logprobs",false},{"response_format",nullptr}},req),"accepted no-op request envelope through live parser");
                check(HttpServerTestAccess::render(server,sockets[0],req),"real Jinja rendering and tokenization");
                const std::vector<int32_t> expected=(lfm||has_bos)?std::vector<int32_t>{1,0}:std::vector<int32_t>{0};
                check(req.prompt_tokens==expected,"LFM BOS inserted exactly once; Qwen unchanged");
                req.prompt_tokens.assign(4096,0); req.max_output=1; req.max_output_from_client=true;
                check(!HttpServerTestAccess::context(server,sockets[0],req),"context overflow rejected before native dispatch");
                req.prompt_tokens.resize(4000); req.max_output=96;
                check(HttpServerTestAccess::context(server,sockets[0],req),"exact 4096-token boundary accepted");
                ParsedRequest stream;
                check(HttpServerTestAccess::parse(server,sockets[0],{{"stream",true}},stream)==!lfm,"stream rejection scoped to LFM Vulkan");
                for (const json & body : {
                    json{{"grammar","root ::= \"x\""}},
                    json{{"extra_body",{{"grammar","root ::= \"x\""}}}},
                    json{{"output_format",{{"type","json_object"}}}},
                    json{{"text",{{"format",{{"type","json_object"}}}}}}
                }) {
                    ParsedRequest constrained;
                    check(HttpServerTestAccess::parse(server,sockets[0],body,constrained)==!lfm,
                          "current upstream constraint aliases blocked only for LFM Vulkan");
                }
                server.shutdown(); server.shutdown();
            }
        }
        unsetenv("LUCE_PPP"); close(sockets[0]);close(sockets[1]);unlink(path.c_str());
        return 0;
    } catch(const std::exception & e) { std::cerr<<"FAIL "<<e.what()<<'\n';return 1; }
}
