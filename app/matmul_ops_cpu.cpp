#include <iostream>
#include "TensorLib.hpp"

using namespace tensor;

static const Device CPU{DeviceType::CPU, 0};

static void print(const std::string& label, const Tensor& t)
{
    std::cout << label << ":\n" << t << "\n";
}

void matmul_basic()
{
    std::cout << "\n---------- matmul basic ----------\n";
    
    Tensor a({2, 3}, ScalarType::Float32, CPU);
    a.fill_arange(1.0, 1.0);    // 1, 2, 3, 4, 5, 6
    print("a", a); 

    Tensor b({3, 4}, ScalarType::Float32, CPU);
    b.fill_arange(7.0, 1.0);    // 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19
    print("b", b);

    Tensor c = a.matmul(b);
    print("c = a.matmul(b)", c); // expect shape {2,4}
}

void matmul_batched()
{
    std::cout << "\n---------- batched matmul ----------\n";
 
    Tensor a({2, 2, 3}, ScalarType::Float32, CPU);
    a.fill_arange(1.0, 1.0);
 
    Tensor b({2, 3, 2}, ScalarType::Float32, CPU);
    b.fill_arange(1.0, 1.0);
 
    // (2x2x3) @ (2x3x2) -> (2x2x2): one 2D matmul per batch entry
    Tensor c = a.matmul(b);
    print("a.matmul(b)", c);
}

int main()
{
    matmul_basic();
    matmul_batched();
    return 0;
}