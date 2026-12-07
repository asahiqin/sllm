# Another implement for llama.c in c

How to run test:
```shell
cmake -B build -G Ninja
cmake --build build -j
ctest --test-dir build --output-on-failure
```