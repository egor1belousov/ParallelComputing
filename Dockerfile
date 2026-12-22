FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ binutils util-linux procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY main.cpp check_matrix.cpp ./
RUN g++ -std=c++17 -O2 -Wall -Wextra -fopenmp main.cpp -o main \
    && g++ -std=c++17 -O2 -Wall -Wextra -fopenmp check_matrix.cpp -o check_matrix

COPY *.py ./
COPY results_original/ results_original/
COPY extra_accuracy/ extra_accuracy/
COPY extra_stability/ extra_stability/
COPY extra_graphs/ extra_graphs/

ENV OMP_DYNAMIC=FALSE MPLBACKEND=Agg
CMD ["./main"]
