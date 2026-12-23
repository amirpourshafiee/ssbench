// A small persistent thread pool. Used instead of OpenMP because Apple's compiler has none, and a second OpenMP
// runtime next to PyTorch's aborts the process. Safe after fork(): the child builds its own pool.
#pragma once
#include <functional>
// Splits [0, n) into at most `threads` consecutive ranges and runs f(begin, end, range index) on each.
void parallel_for(int n, int threads, const std::function<void(int, int, int)>& f);
