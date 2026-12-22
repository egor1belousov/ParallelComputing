#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <omp.h>
#include <array>
#include <string>
#include <stdexcept>

using namespace std;

const double PI = acos(-1.0);

// Ядро интегрального уравнения
double kernel(double x, double t) {
    double s = sin((x + t) / 2.0);
    double c = cos((x + t) / 2.0);
    return 1.0 / (s * s + 0.25 * c * c);
}

// Правая часть
double rightPart(double x) {
    return (5.0 + 3.0 * cos(2.0 * x)) / (16.0 * PI);
}

// Точное решение для проверки
double exactSolution(double x) {
    return (25.0 + 27.0 * cos(2.0 * x)) / (160.0 * PI);
}

// Формирование СЛАУ методом средних прямоугольников
int buildSystem(int n, int p, vector<double>& x,
                vector<vector<double>>& A,
                vector<double>& b, vector<double>& u) {
    double h = 2.0 * PI / n;
    int actualThreads = 1;

    // Узлы квадратурной формулы (нумерация с нуля)
    for (int i = 0; i < n; ++i)
        x[i] = (i + 0.5) * h;

    // Каждый поток заполняет свои строки матрицы
    #pragma omp parallel num_threads(p)
    {
        #pragma omp single
        actualThreads = omp_get_num_threads();

        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            b[i] = rightPart(x[i]);
            u[i] = exactSolution(x[i]);

            for (int j = 0; j < n; ++j) {
                A[i][j] = kernel(x[i], x[j]) / (2.0 * n);
                if (i == j)
                    A[i][j] += 1.0;
            }
        }
    }

    return actualThreads;
}

// Результат итерационного метода
struct SolverResult {
    vector<double> y;
    int iterations;
    double delta;
    bool converged;
};

// Последовательный метод Якоби
SolverResult jacobiSequential(const vector<vector<double>>& A,
                              const vector<double>& b,
                              double eps, int kmax) {
    int n = static_cast<int>(b.size());
    vector<double> y_old(n, 0.0), y_new(n, 0.0);
    double delta = 0.0;

    for (int k = 1; k <= kmax; ++k) {
        delta = 0.0;

        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = 0; j < n; ++j) {
                if (j != i)
                    sum += A[i][j] * y_old[j];
            }

            y_new[i] = (b[i] - sum) / A[i][i];
            delta = max(delta, abs(y_new[i] - y_old[i]));
        }

        // Новое приближение становится текущим
        y_old.swap(y_new);

        if (delta <= eps)
            return {y_old, k, delta, true};
    }

    return {y_old, kmax, delta, false};
}

// Равномерная норма разности двух векторов
double maxError(const vector<double>& y, const vector<double>& u) {
    double error = 0.0;
    for (size_t i = 0; i < y.size(); ++i)
        error = max(error, abs(y[i] - u[i]));
    return error;
}

// Обновление одного блока: сначала считаем все компоненты,
// затем записываем их в общий вектор.
void updateSeidelBlock(const vector<vector<double>>& A,
                       const vector<double>& b, vector<double>& y,
                       vector<double>& blockValues,
                       int first, int last, bool reverse) {
    int n = static_cast<int>(b.size());

    for (int offset = 0; offset < last - first; ++offset) {
        int i = reverse ? last - 1 - offset : first + offset;
        double sum = 0.0;

        for (int j = 0; j < n; ++j) {
            if (j != i)
                sum += A[i][j] * y[j];
        }

        blockValues[i - first] = (b[i] - sum) / A[i][i];
    }

    // Внутри блока все значения вычислены по одному приближению.
    for (int i = first; i < last; ++i)
        y[i] = blockValues[i - first];
}

// Последовательный блочный метод Зейделя, вариант III
SolverResult seidelSequential(const vector<vector<double>>& A,
                              const vector<double>& b,
                              int blockSize, double eps, int kmax) {
    int n = static_cast<int>(b.size());
    vector<double> y(n, 0.0), old(n, 0.0);
    vector<double> blockValues(min(blockSize, n));
    double delta = 0.0;
    int lastBlock = ((n - 1) / blockSize) * blockSize;

    for (int k = 1; k <= kmax; ++k) {
        old = y;

        // Прямой проход по блокам
        for (int first = 0; first < n; first += blockSize)
            updateSeidelBlock(A, b, y, blockValues, first,
                              min(first + blockSize, n), false);

        // Обратный проход, включая последний неполный блок
        for (int first = lastBlock; first >= 0; first -= blockSize)
            updateSeidelBlock(A, b, y, blockValues, first,
                              min(first + blockSize, n), true);

        // Проверка после полного шага (двух проходов)
        delta = maxError(y, old);
        if (delta <= eps)
            return {y, k, delta, true};
    }

    return {y, kmax, delta, false};
}

// Норма невязки СЛАУ
double residualNorm(const vector<vector<double>>& A,
                    const vector<double>& b, const vector<double>& y) {
    double residual = 0.0;
    int n = static_cast<int>(b.size());

    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j)
            sum += A[i][j] * y[j];
        residual = max(residual, abs(sum - b[i]));
    }

    return residual;
}

// Параллельный метод Якоби
SolverResult jacobiParallel(const vector<vector<double>>& A,
                            const vector<double>& b, int p,
                            double eps, int kmax, int& actualThreads) {
    int n = static_cast<int>(b.size());
    vector<double> y_old(n, 0.0), y_new(n, 0.0);
    double delta = 0.0;
    int iterations = 0;
    bool converged = false;

    #pragma omp parallel num_threads(p)
    {
        #pragma omp single
        actualThreads = omp_get_num_threads();

        for (int k = 1; k <= kmax; ++k) {
            #pragma omp single
            delta = 0.0;

            #pragma omp for schedule(static) reduction(max:delta)
            for (int i = 0; i < n; ++i) {
                double sum = 0.0;
                for (int j = 0; j < n; ++j) {
                    if (j != i)
                        sum += A[i][j] * y_old[j];
                }
                y_new[i] = (b[i] - sum) / A[i][i];
                delta = max(delta, abs(y_new[i] - y_old[i]));
            }

            #pragma omp single
            {
                y_old.swap(y_new);
                iterations = k;
                converged = delta <= eps;
            }

            // После неявного барьера все потоки выходят вместе.
            if (converged)
                break;
        }
    }

    return {y_old, iterations, delta, converged};
}

// Эту функцию вызывают все потоки одной параллельной области.
void updateSeidelBlockParallel(
    const vector<vector<double>>& A, const vector<double>& b,
    vector<double>& y, vector<double>& blockValues,
    int first, int last, bool reverse) {

    int n = static_cast<int>(b.size());

    // Все компоненты блока вычисляются независимо.
    #pragma omp for schedule(static)
    for (int offset = 0; offset < last - first; ++offset) {
        int i = reverse ? last - 1 - offset : first + offset;
        double sum = 0.0;

        for (int j = 0; j < n; ++j) {
            if (j != i)
                sum += A[i][j] * y[j];
        }

        blockValues[i - first] = (b[i] - sum) / A[i][i];
    }

    // Барьер omp for гарантирует готовность всех компонент.
    #pragma omp single
    {
        for (int i = first; i < last; ++i)
            y[i] = blockValues[i - first];
    }
    // Неявный барьер single завершает обновление блока.
}

// Параллельный блочный метод Зейделя III
SolverResult seidelParallel(const vector<vector<double>>& A,
                            const vector<double>& b, int p,
                            int blockSize, double eps, int kmax,
                            int& actualThreads) {
    int n = static_cast<int>(b.size());
    vector<double> y(n, 0.0), old(n, 0.0);
    vector<double> blockValues(min(blockSize, n));
    int lastBlock = ((n - 1) / blockSize) * blockSize;
    int iterations = 0;
    double delta = 0.0;
    bool converged = false;

    #pragma omp parallel num_threads(p)
    {
        #pragma omp single
        actualThreads = omp_get_num_threads();

        for (int k = 1; k <= kmax; ++k) {
            #pragma omp single
            old = y;

            // Блоки обрабатываются последовательно,
            // а строки внутри блока — параллельно.
            for (int first = 0; first < n; first += blockSize)
                updateSeidelBlockParallel(A, b, y, blockValues, first,
                                          min(first + blockSize, n), false);

            for (int first = lastBlock; first >= 0; first -= blockSize)
                updateSeidelBlockParallel(A, b, y, blockValues, first,
                                          min(first + blockSize, n), true);

            #pragma omp single
            {
                delta = maxError(y, old);
                iterations = k;
                converged = delta <= eps;
            }

            if (converged)
                break;
        }
    }

    return {y, iterations, delta, converged};
}

// Норма итерационной матрицы Якоби (не входит в замеры).
double jacobiNorm(const vector<vector<double>>& A) {
    double q = 0.0;
    for (size_t i = 0; i < A.size(); ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < A.size(); ++j)
            if (i != j) sum += abs(A[i][j]);
        q = max(q, sum / abs(A[i][i]));
    }
    return q;
}

bool finiteResult(const SolverResult& r) {
    return isfinite(r.delta) && all_of(r.y.begin(), r.y.end(),
                                      [](double a) { return isfinite(a); });
}

int main(int argc, char* argv[]) {
    bool csv = false, diagnostic = false;
    int order = 0, kmax = 500;
    double eps = 0.0001;
    try {
        for (int i = 1; i < argc; ++i) {
            string arg = argv[i];
            if (arg == "--csv") csv = true;
            else if (arg == "--diagnostic") diagnostic = true;
            else if (arg == "--order" || arg == "--eps" || arg == "--kmax") {
                if (++i >= argc) throw invalid_argument("нет значения параметра");
                string val = argv[i];
                size_t used = 0;
                if (arg == "--eps") eps = stod(val, &used);
                else if (arg == "--kmax") kmax = stoi(val, &used);
                else order = stoi(val, &used);
                if (used != val.size()) throw invalid_argument("некорректное число");
            } else throw invalid_argument("неизвестный параметр " + arg);
        }
        if (order < 0 || order > 3 || !isfinite(eps) || eps <= 0 || kmax <= 0)
            throw invalid_argument("параметры вне допустимого диапазона");
    } catch (const exception& e) {
        cerr << "Ошибка: " << e.what() << '\n';
        return 1;
    }

    int n, p;
    if (!csv) cout << "Введите размерность n и число потоков p: ";
    if (!(cin >> n >> p) || n <= 0 || p <= 0 ||
        p > omp_get_num_procs() || (diagnostic && p != 1)) {
        cerr << "Некорректные параметры n, p. Доступно: " << omp_get_num_procs() << '\n';
        return 1;
    }
    omp_set_dynamic(0);
    vector<double> x(n), b(n), u(n);
    vector<vector<double>> A(n, vector<double>(n));
    int actualBuild = buildSystem(n, p, x, A, b, u);
    if (actualBuild != p) {
        cerr << "Число потоков формирования СЛАУ не совпало с заданным\n";
        return 2;
    }
    cout << setprecision(17);
    if (diagnostic) {
        auto r = jacobiSequential(A, b, eps, kmax);
        if (!finiteResult(r)) return 2;
        cout << "n,eps,kmax,q_jacobi,exact_residual,iterations,converged,delta,error,residual\n";
        cout << n << ',' << eps << ',' << kmax << ',' << jacobiNorm(A)
             << ',' << residualNorm(A, b, u) << ',' << r.iterations
             << ',' << r.converged << ',' << r.delta << ',' << maxError(r.y, u)
             << ',' << residualNorm(A, b, r.y) << '\n';
        return 0;
    }

    // Четыре реализации измеряются в чередующемся порядке.
    // Контрольные нормы и вывод результатов выполняются после всех замеров.
    array<SolverResult, 4> r;
    array<double, 4> time{};
    array<int, 4> threads{1, 0, 1, 0};
    for (int j = 0; j < 4; ++j) {
        int which = (j + order) % 4;
        double start = omp_get_wtime();
        switch (which) {
            case 0: r[0] = jacobiSequential(A, b, eps, kmax); break;
            case 1: r[1] = jacobiParallel(A, b, p, eps, kmax, threads[1]); break;
            case 2: r[2] = seidelSequential(A, b, p, eps, kmax); break;
            case 3: r[3] = seidelParallel(A, b, p, p, eps, kmax, threads[3]); break;
        }
        time[which] = omp_get_wtime() - start;
    }
    if (threads[1] != p || threads[3] != p ||
        !all_of(r.begin(), r.end(), finiteResult)) {
        cerr << "Ошибка числа потоков или нечисловой результат\n";
        return 2;
    }

    // Базовый Зейдель B=1 считается дополнительно, вне замеров.
    // При p=1 это уже измеренное последовательное решение.
    SolverResult base = p == 1 ? r[2] : seidelSequential(A, b, 1, eps, kmax);
    if (!finiteResult(base)) return 2;
    const char* methods[] = {"jacobi", "seidel"};
    if (csv) {
        cout << "n,p,method,block_size,build_threads,parallel_threads,order,eps,kmax,"
                "seq_time_s,parallel_time_s,seq_iterations,iterations,seq_converged,converged,"
                "seq_delta,delta,seq_error,error,seq_residual,residual,"
                "solution_difference,base_difference,exact_residual,q_jacobi\n";
    } else {
        cout << "\nШаг h = " << 2.0 * PI / n
             << "\nФактическое число потоков формирования: " << actualBuild << '\n';
    }
    double exactResidual = residualNorm(A, b, u);
    double q = jacobiNorm(A);
    for (int m = 0; m < 2; ++m) {
        int s = 2 * m, a = s + 1;
        double es = maxError(r[s].y, u), ep = maxError(r[a].y, u);
        double rs = residualNorm(A, b, r[s].y), rp = residualNorm(A, b, r[a].y);
        double diff = maxError(r[a].y, r[s].y);
        double diffBase = maxError(r[a].y, m == 0 ? r[0].y : base.y);
        if (csv) {
            cout << n << ',' << p << ',' << methods[m] << ',' << (m == 0 ? 0 : p)
                 << ',' << actualBuild << ',' << threads[a] << ',' << order
                 << ',' << eps << ',' << kmax << ',' << time[s] << ',' << time[a]
                 << ',' << r[s].iterations << ',' << r[a].iterations
                 << ',' << r[s].converged << ',' << r[a].converged
                 << ',' << r[s].delta << ',' << r[a].delta
                 << ',' << es << ',' << ep << ',' << rs << ',' << rp
                 << ',' << diff << ',' << diffBase << ',' << exactResidual << ',' << q << '\n';
        } else {
            cout << "\n" << (m == 0 ? "Метод Якоби" : "Блочный метод Зейделя III") << '\n';
            if (m == 1) cout << "Размер блока: " << p << '\n';
            for (int j : {s, a}) {
                cout << (j == s ? "Последовательная" : "Параллельная") << " реализация\n"
                     << "Число итераций: " << r[j].iterations << '\n'
                     << "Критерий точности выполнен: " << (r[j].converged ? "да" : "нет") << '\n'
                     << "Норма разности итераций = " << r[j].delta << '\n'
                     << "Норма y-u = " << (j == s ? es : ep) << '\n'
                     << "Норма A*y-b = " << (j == s ? rs : rp) << '\n'
                     << "Время решения (с): " << time[j] << '\n';
            }
            cout << "Различие при одинаковом размере блока = " << diff << '\n'
                 << "Различие с базовым последовательным решением = " << diffBase << '\n';
        }
    }
    if (!csv) cout << "\nНорма A*u-b = " << exactResidual << "\nНорма матрицы Якоби = " << q << '\n';
    return 0;
}
