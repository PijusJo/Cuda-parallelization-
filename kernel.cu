#include <iostream>
#include <thread>
#include <windows.h>
#include <mutex>
#include <vector>
#include <condition_variable>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <cmath>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include "json.hpp"


using namespace std;

using json = nlohmann::json;


struct stud {
    char name[15];
    int  year;
    double grade;
};

cudaError_t CalcWithCuda(stud* arr, unsigned int size);


__device__ int Outputed = 0;
__device__ int taken = 0;
__device__ stud Students[1000];


__global__ void addKernel(stud* arr, int arrsize)
{
	int totalThreads = gridDim.x * blockDim.x;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
	int i = x;
    
    while (i < arrsize) {
        stud newstud = arr[i];
        int grade = round(newstud.grade);
        int charlen = 0;
        for (int i = 0; i < 15;i++) {
            if (newstud.name[i] == ' ') {
                charlen = i;
                break;
            }
        }
        char Class;
        switch (grade) {
        case 10: Class = 'A'; break;
        case 9:  Class = 'B'; break;
        case 8:  Class = 'C'; break;
        case 7:  Class = 'D'; break;
        case 6:  Class = 'E'; break;
        default: Class = 'F'; break;
        }
        newstud.name[charlen] = '-';
        newstud.name[charlen + 1] = '0' + (newstud.year % 10);
        newstud.name[charlen + 2] = Class;
        if (grade > 7) {
            int j = atomicAdd(&Outputed, 1);
            Students[j] = newstud;
        }
        i += totalThreads;
    }
}

int main()
{
    ifstream input_file("DataSet_1.json");
    json text;
    text = json::parse(input_file);
    input_file.close();

    cout << text["students"].dump(4) << endl;
    cout << endl;

    cout << "Duomenu eiluciu skaicius: " << text["students"].size() << endl;
    cout << endl;
    int arrSize = text["students"].size();

    vector<stud> arr;

    for (const auto& i : text["students"]) {
        stud stuud;
        string txt = i["name"];
        for (int i = 0; i < 14; i++) {
            if (i < txt.length())
                stuud.name[i] = txt[i];
            else
                stuud.name[i] = ' ';
        }
        stuud.name[14] = '\0';
        stuud.year = i["year"];
        stuud.grade = i["grade"];
        arr.push_back(stuud);
    }


    // Add vectors in parallel.
    cudaError_t cudaStatus = CalcWithCuda(arr.data(), arrSize);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "addWithCuda failed!");
        return 1;
    }
    int hostOutputed = 0;
    stud hostStudents[1000];

    cudaMemcpyFromSymbol(&hostOutputed, Outputed, sizeof(int), 0, cudaMemcpyDeviceToHost);
    cout << endl << "Gauta Resultatu: " << hostOutputed << endl << endl;
    
    //Copy Students[] from GPU to hostStudents[]
    cudaError_t copyStatus = cudaMemcpyFromSymbol(hostStudents, Students, sizeof(stud) * 1000, 0, cudaMemcpyDeviceToHost);


    if (copyStatus != cudaSuccess) {
        fprintf(stderr, "cudaMemcpyFromSymbol failed: %s\n", cudaGetErrorString(copyStatus));
        return 1;
    }

    //Print Students
    for (int i = 0; i < hostOutputed; i++) {
            cout << "i = " << setw(4) << i << "  || "
                << hostStudents[i].name << " "
                << hostStudents[i].year << " "
                << hostStudents[i].grade << endl;
        
    }

    cudaStatus = cudaDeviceReset();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaDeviceReset failed!");
        return 1;
    }

    return 0;
}

// Helper function for using CUDA to add vectors in parallel.
cudaError_t CalcWithCuda(stud* arr, unsigned const int size)
{
    stud* d_arr;
    cudaError_t cudaStatus;

    // Choose which GPU to run on, change this on a multi-GPU system.
    cudaStatus = cudaSetDevice(0);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaSetDevice failed!  Do you have a CUDA-capable GPU installed?");
        goto Error;
    }

    // Allocate GPU buffers for input.
    cudaStatus = cudaMalloc((void**)&d_arr, size * sizeof(stud));
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed!");
        goto Error;
    }

    // Copy input arrays from host memory to GPU buffers.
    cudaStatus = cudaMemcpy(d_arr, arr, size * sizeof(stud), cudaMemcpyHostToDevice);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy failed!");
        goto Error;
    }

   
    addKernel <<<4, 32 >> > (d_arr, size);

    cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "addKernel launch failed: %s\n", cudaGetErrorString(cudaStatus));
        goto Error;
    }

    
    cudaStatus = cudaDeviceSynchronize();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaDeviceSynchronize returned error code %d after launching addKernel!\n", cudaStatus);
        goto Error;
    }

Error:
    cudaFree(d_arr);
    
    return cudaStatus;
}
