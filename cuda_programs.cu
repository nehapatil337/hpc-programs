#include <stdio.h>
#include <cuda_runtime.h>

#define N 3
#define VECTOR_SIZE 10

// ---------------- VECTOR ADDITION ----------------

__global__ void vectorAdd(int *A, int *B, int *C)
{
    int i = threadIdx.x;

    if (i < VECTOR_SIZE)
    {
        C[i] = A[i] + B[i];
    }
}

// ---------------- MATRIX MULTIPLICATION ----------------

__global__ void matrixMul(int A[N][N], int B[N][N], int C[N][N])
{
    int row = threadIdx.y;
    int col = threadIdx.x;

    int sum = 0;

    for (int k = 0; k < N; k++)
    {
        sum += A[row][k] * B[k][col];
    }

    C[row][col] = sum;
}

// ---------------- MAIN FUNCTION ----------------

int main()
{
    // ========== VECTOR ADDITION ==========

    int h_A[VECTOR_SIZE] = {1,2,3,4,5,6,7,8,9,10};
    int h_B[VECTOR_SIZE] = {10,9,8,7,6,5,4,3,2,1};
    int h_C[VECTOR_SIZE];

    int *d_A, *d_B, *d_C;

    int size = VECTOR_SIZE * sizeof(int);

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    vectorAdd<<<1, VECTOR_SIZE>>>(d_A, d_B, d_C);

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    printf("VECTOR ADDITION RESULT:\\n");

    for(int i = 0; i < VECTOR_SIZE; i++)
    {
        printf("%d + %d = %d\\n", h_A[i], h_B[i], h_C[i]);
    }

    // ========== MATRIX MULTIPLICATION ==========

    int A[N][N] = {
        {1,2,3},
        {4,5,6},
        {7,8,9}
    };

    int B[N][N] = {
        {1,0,0},
        {0,1,0},
        {0,0,1}
    };

    int C[N][N];

    int (*d_MA)[N], (*d_MB)[N], (*d_MC)[N];

    int matrixSize = N * N * sizeof(int);

    cudaMalloc((void**)&d_MA, matrixSize);
    cudaMalloc((void**)&d_MB, matrixSize);
    cudaMalloc((void**)&d_MC, matrixSize);

    cudaMemcpy(d_MA, A, matrixSize, cudaMemcpyHostToDevice);
    cudaMemcpy(d_MB, B, matrixSize, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(N, N);

    matrixMul<<<1, threadsPerBlock>>>(d_MA, d_MB, d_MC);

    cudaMemcpy(C, d_MC, matrixSize, cudaMemcpyDeviceToHost);

    printf("\\nMATRIX MULTIPLICATION RESULT:\\n");

    for(int i = 0; i < N; i++)
    {
        for(int j = 0; j < N; j++)
        {
            printf("%d ", C[i][j]);
        }
        printf("\\n");
    }

    // Free GPU memory

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    cudaFree(d_MA);
    cudaFree(d_MB);
    cudaFree(d_MC);

    return 0;
}