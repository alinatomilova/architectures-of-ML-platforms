## Домашнее задание No 2

Реализовать для GPU с использованием OpenCL или CUDA:
1. Функции арифметических операций (`+`, `-`, `*`, `/`).
2. Функции reduction для элементов массива: суммa элементов и среднего значения.
3. Функции активации `SiLU`, `GELU` (аппроксимации).
4. Функция матричного умножения (лучше с использованием тайлов).
5. п.1-4 реализовать с использованием обобщенного подхода (шаблоны С++, callable объекты) с минимальным дублированием кода. 
    - Создать класс для работы с буфером данных на GPU, с методами загрузки данных с хоста и выгрузки на хоста
    - Создать класс или классы для инициализации инфраструктуры OpenCL или CUDA, использовать RAII
    - API математических функций не должен работать с типами OpenCL на прямую, надо скрыть внутреннюю реализацию
    - Помнить когда надо делать синхронизацию
    - Для загрузки ядер потребуется отдельная сущность или сущности для однократной загрузки и создания объекта ядра    
7. Тесты на корректность (можно использовать Scalar реализацию как опорную).
8. Нагрузочные тесты для GPU реализаций, для разного размера данных, разного размера блока, и типов данных.

**Отчет:** [REPORT.md](REPORT.md)

## Сборка и запуск

- Клонирование репозитория

```bash
git clone git@github.com:alinatomilova/architectures-of-ML-platforms.git
cd architectures-of-ML-platforms
git checkout hw2
cd hw2
```

- Сборка

```bash
cmake -S . -B build          # Release по умолчанию
cmake --build build -j
```

Нужны OpenCL (на macOS встроен) и CMake >= 3.16. GoogleTest и Google Benchmark берутся из системы (`brew install googletest google-benchmark`, нужен benchmark >= 1.8) или скачиваются автоматически.

Отключить: `-DGPU_HW_BUILD_TESTS=OFF`, `-DGPU_HW_BUILD_BENCHMARKS=OFF`.

- Запуск

```bash
./build/demo                         # демо API
./build/gpu_tests                    # тесты корректности (GoogleTest)
./build/gpu_bench                    # нагрузочные тесты (Google Benchmark)
```

Устройство: переменные `GPU_VENDOR` (подстрока: apple, nvidia, amd, intel) и `GPU_INDEX`, например `GPU_VENDOR=apple ./build/gpu_tests`.

## Структура hw2

- `include/gpu/` - публичный API без типов OpenCL (`ops.hpp`, `functors.hpp`, `buffer.hpp`, `gpu_manager.hpp`)
- `src/` - всё, что использует OpenCL: контекст, память, `KernelRegistry`
- `tests/` - GoogleTest: `test_ops.cpp`, `test_infra.cpp`
- `bench/` - Google Benchmark: `bench_ops.cpp`
- `common/gpu_env.hpp` - общий выбор устройства для тестов и бенчмарков