//
// Created by asahiqin on 2026/12/7.
//

#ifndef SLLM_ARENA_H
#define SLLM_ARENA_H
struct ArenaMemory
{
    void *pool;
};
bool allocate();
#endif //SLLM_ARENA_H
