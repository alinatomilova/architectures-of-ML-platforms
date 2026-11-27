#pragma once
// Общий доступ к устройству для тестов и бенчмарков
// Пример: GPU_VENDOR=apple GPU_INDEX=0 ./build/gpu_tests
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>

#include "gpu/gpu.hpp"

namespace gpu_env {

struct State {
    std::unique_ptr<gpu::GPUManager> manager;
    std::string error;
};

inline State& state() {
    static State instance = [] {
        State s;
        try {
            const char* vendor = std::getenv("GPU_VENDOR");
            const char* index = std::getenv("GPU_INDEX");
            s.manager = std::make_unique<gpu::GPUManager>(
                vendor != nullptr ? vendor : "",
                index != nullptr ? static_cast<unsigned>(std::stoul(index)) : 0u);
        } catch (const std::exception& e) {
            s.error = e.what();
        }
        return s;
    }();
    return instance;
}

inline gpu::GPUManager* manager() { return state().manager.get(); }
inline const std::string& error() { return state().error; }

}  // namespace gpu_env