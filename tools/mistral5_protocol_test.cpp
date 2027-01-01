#include "engine/output_parser.h"
#include <iostream>

using namespace ni;

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  Tokenizer t;
  t.load(std::string(argv[1]) + "/tokenizer.json");
  // Reference generated with Hugging Face tokenizers on the Nano tokenizer.
  if (t.encode("A 1234567\nÖsterreich: 4096. xy_00003") != std::vector<int>{1065, 1032, 1049, 16557, 28299, 1010, 4199,
                                                                            31010, 1058, 1032, 1052, 30016, 1046, 65548,
                                                                            1095, 1372, 5505})
    throw std::runtime_error("Mistral tokenizer mismatch");
  auto tools = ojson::parse(R"([{"type":"function","function":{"name":"read_file"}}])");
  auto parse = [&](std::string text, bool ended = true) {
    OutputParser parser(t, 34, 35, 9, 2, false, true, tools, false, false, {}, CallFormat::Mistral5);
    std::vector<ToolCall> calls;
    auto collect = [&](ChatDelta d) {
      if (d.content.find("[ARGS]") != std::string::npos) throw std::runtime_error("orphan args leaked");
      for (auto& c : d.tool_calls) calls.push_back(c);
    };
    for (int id : t.encode(text)) collect(parser.push(id));
    collect(parser.finish(ended));
    return calls;
  };
  std::string call = R"([TOOL_CALLS]read_file[ARGS]{"path":"Ö.txt"})";
  auto actual = parse("[THINK]check[/THINK]" + call + call);
  if (actual.size() != 2 || actual[0].name != "read_file" || actual[1].arguments != R"({"path":"Ö.txt"})")
    throw std::runtime_error("lost tool or arguments");
  for (auto text : {"[ARGS]{}", "[TOOL_CALLS]other[ARGS]{}", "[TOOL_CALLS]read_file[ARGS]{",
                    "[TOOL_CALLS]read_file[ARGS][]", "[THINK][TOOL_CALLS]read_file[ARGS]{}[/THINK]"})
    if (!parse(text).empty()) throw std::runtime_error("invalid tool accepted");
  if (!parse(call, false).empty()) throw std::runtime_error("truncated call accepted");
  std::cout << "Mistral tokenizer and tool parser passed\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
