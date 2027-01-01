#include "model/mistral5_policy.h"
#include <iostream>
#include <stdexcept>

using ni::mistral5::KernelPolicy;

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  bool fast = std::string_view(argv[1]) == "fast";
  setenv("KAPITSA_PROFILE", argv[1], 1);
  for (auto key : {"NI_M5_GROUPS", "NI_M5_SPLIT", "NI_M5_GATHER", "NI_M5_CHUNK", "NI_M5_HEADS4"})
    unsetenv(key);
  KernelPolicy p;
  if (p.groups != fast || p.heads4 != fast || p.chunk != (fast ? 2048 : 64) ||
      p.width != (fast ? 32 : 4) || p.shards != (fast ? 128 : 0))
    throw std::runtime_error("profile defaults");
  setenv("NI_M5_GROUPS", "1", 1);
  setenv("NI_M5_CHUNK", "8192", 1);
  setenv("NI_M5_GATHER", "16", 1);
  setenv("NI_M5_HEADS4", "0", 1);
  setenv("NI_M5_SPLIT", "0", 1);
  KernelPolicy overrides;
  if (overrides.chunk != 8192 || overrides.width != 16 || overrides.heads4 || overrides.shards ||
      p.chunk == overrides.chunk)
    throw std::runtime_error("explicit overrides or policy snapshot");
  setenv("NI_M5_GROUPS", "0", 1);
  if (KernelPolicy{}.chunk != 64) throw std::runtime_error("unsafe chunk without grouping");
  std::cout << "Nano policy passed\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
