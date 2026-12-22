// Контроль формирования СЛАУ без изменений в основном решателе.
#define main solver_main
#include "main.cpp"
#undef main

int main() {
    const int n = 4;
    int p = min(4, omp_get_num_procs());
    vector<double> x(n), b(n), u(n), x1(n), b1(n), u1(n);
    vector<vector<double>> A(n, vector<double>(n)), A1 = A;
    omp_set_dynamic(0);
    int actual = buildSystem(n, p, x, A, b, u);
    buildSystem(n, 1, x1, A1, b1, u1);
    cout << fixed << setprecision(8);
    auto print = [](const vector<double>& v) {
        for (double a : v) cout << setw(13) << a;
        cout << '\n';
    };
    cout << "n=" << n << ", p=" << actual << "\nx:\n"; print(x);
    cout << "A:\n";
    for (const auto& row : A) print(row);
    cout << "b:\n"; print(b);
    cout << "u:\n"; print(u);
    cout << scientific << "||Au-b|| = " << residualNorm(A, b, u)
         << "\n||A_parallel-A_sequential|| (max element) = ";
    double diff = 0;
    for (int i = 0; i < n; ++i) diff = max(diff, maxError(A[i], A1[i]));
    cout << diff << "\n||b_parallel-b_sequential|| = " << maxError(b, b1) << '\n';
    return actual == p && diff == 0 && maxError(b,b1)==0 ? 0 : 1;
}
