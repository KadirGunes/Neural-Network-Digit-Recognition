#include <cstdio>
#include <cuda_runtime.h>
#include "NeuralNetwork.h"

using namespace Neural_Network;

//GPU

//Helper Func
__device__ double GetConnectionWeigth(double* connection, size_t offset,  unsigned int n0, unsigned int n1)
{
	return connection[n0 * offset + n1];
}

//Activation Funcs
__device__ double d_Normalize(uint8_t x)
{
	return x / 255.0;
}

__device__ double d_Relu(double x)
{
	return (x > 0.0) ? x : 0.0;
}

__device__ double d_Last(double x, double sum)
{
	return exp(x) / sum;
}

//ForwardPass
__global__ void ForwardPassBegin(Node* l0, uint8_t* pixels, double* layer0_output)
{
	layer0_output[threadIdx.x] = d_Normalize(pixels[threadIdx.x] + l0[threadIdx.x].bias);
}

__global__ void ForwardPassIterate(Node* l0, size_t size_l0, Node* l1, size_t size_l1, double* connection, size_t size_connection, double* layer0_output, double* layer1_output)
{
	double weigthed_sum = 0.0;

	for (size_t i = 0; i < size_l0; i++)
	{
		weigthed_sum += layer0_output[i] * GetConnectionWeigth(connection, size_l1, i, threadIdx.x);
	}

	layer1_output[threadIdx.x] = d_Relu(weigthed_sum + l0[threadIdx.x].bias);
}

__global__ void ForwardPassEnd(Node* l0, size_t size_l0, Node* l1, size_t size_l1, double* connection, size_t size_connection, double* layer0_output, double* layer1_output)
{
	double weigthed_sum = 0.0;

	for (size_t i = 0; i < size_l0; i++)
	{
		weigthed_sum += layer0_output[i] * GetConnectionWeigth(connection, size_l1, i, threadIdx.x);
	}

	//Change from line 59 to 69 (idea: use some sort of static double ??)
	layer1_output[threadIdx.x] = weigthed_sum;

	//Syncronize threads
	__syncthreads();

	double sum = 0.0;
	for (size_t i = 0; i < size_l1; i++)
	{
		sum += exp(layer1_output[threadIdx.x]);
	}

	layer1_output[threadIdx.x] = d_Last(weigthed_sum + l0[threadIdx.x].bias, sum);
}

//Backpropagation

//Note: After adding choosing activation and loss functions, this code has to be change.
__global__ void Improve_OutputNodes_Bias(Node* l, size_t l_size, double* l_roc, double* output, uint8_t* label)
{
	double roc = 0.0;

	if (threadIdx.x == *label)
	{
		roc = output[threadIdx.x] - 1.0;
	}
	else
	{
		roc = output[threadIdx.x];
	}

	l_roc[threadIdx.x] = roc;
	l[threadIdx.x].bias -= 0.1 * roc;
}

__global__ void Improve_HiddenNodes_Bias(Node* l0, Node* l1, size_t size_1, double* l0_roc, double* l1_roc, double* connection, double* output)
{
	double sum = 0.0;

	for (size_t i = 0; i < size_1; i++)
	{
		sum += l1_roc[i] * GetConnectionWeigth(connection, size_1, threadIdx.x, i);
	}
	
	double roc = (output[threadIdx.x] > 0.0) ? sum : 0.0;
	
	l0_roc[threadIdx.x] = roc;
	l0[threadIdx.x].bias -= 0.1 * roc;
}

//Temp
__global__ void PrintConnection(uint8_t* img)
{
	for (unsigned int i = 0; i < 784; i++)
	{
		if (img[i] > 0)
		{
			printf("#");
		}
		else
		{
			printf("_");
		}

		if ((i + 1) % 28 == 0)
		{
			printf("\n");
		}
	}
}

__global__ void Print(double* img, unsigned int n)
{
	for (unsigned int i = 0; i < n; i++)
	{
		printf("%f\n", img[i]);
	}
}

__global__ void Test(Node* n)
{
	printf("%f", n[0].bias);
}


//Read DataSet
//Free train_imagesData
void DataReading(string features_path, string target_path, uint8_t** pixels, uint8_t** labels)
{
	vector<ImageData> train_images = Read_DataSet(features_path, target_path);

	cudaMalloc(pixels, 784 * sizeof(uint8_t) * train_images.size());
	cudaMalloc(labels, sizeof(uint8_t) * train_images.size());

	for (int i = 0; i < train_images.size(); i++)
	{
		cudaMemcpy(*pixels + i * 784 * sizeof(uint8_t), train_images.at(i).raw_data, 784 * sizeof(uint8_t), cudaMemcpyHostToDevice);
		cudaMemcpy(*labels + i * sizeof(uint8_t), &train_images.at(i).label, sizeof(uint8_t), cudaMemcpyHostToDevice);
	}
}

//GPU Memory
void ReadNodes(vector<Layer> layers, vector<Node*>& d_nodes)
{
	for (int i = 0; i < layers.size(); i++)
	{
		d_nodes.push_back(nullptr);

		cudaMalloc(&d_nodes[i], layers.at(i).NodeCount() * sizeof(Node));
		cudaMemcpy(d_nodes[i], layers.at(i).GetNodesData(), layers.at(i).NodeCount() * sizeof(Node), cudaMemcpyHostToDevice);
	}
}

void Create_ROCs_of_Nodes(vector<Layer> layers, vector<double*>& d_nodes)
{
	for (int i = 0; i < layers.size(); i++)
	{
		d_nodes.push_back(nullptr);

		cudaMalloc(&d_nodes[i], layers.at(i).NodeCount() * sizeof(double));
	}
}

void ReadConnections(vector<ConnectionHandler> connection_handlers, vector<double*>& d_connections)
{
	for (int i = 0; i < connection_handlers.size(); i++)
	{
		d_connections.push_back(nullptr);

		cudaMalloc(&d_connections[i], connection_handlers.at(i).ConnectionCount() * sizeof(double));
		cudaMemcpy(d_connections[i], connection_handlers.at(i).ConnectionsData(), connection_handlers.at(i).ConnectionCount() * sizeof(double), cudaMemcpyHostToDevice);
	}
}


//Training
void ForwardPass(const vector<Layer>& layer, const vector<ConnectionHandler>& connectionHandler, const vector<Node*>& d_nodes, const vector<double*>& d_connections, vector<double*>& outputs, uint8_t* pixels)
{
	ForwardPassBegin<<<1, 784>>>(d_nodes.at(0), pixels, outputs.at(0));
	cudaDeviceSynchronize();

	
	for (size_t i = 0; i < d_nodes.size() - 2; i++)
	{
		unsigned int threadNums = static_cast<unsigned int>(layer.at(i+1).NodeCount());

		ForwardPassIterate<<<1, threadNums>>>(d_nodes.at(i), layer.at(i).NodeCount(), 
											  d_nodes.at(i+1), layer.at(i+1).NodeCount(), 
											  d_connections.at(i), connectionHandler.at(i).ConnectionCount(),
											  outputs.at(i), outputs.at(i+1));
		cudaDeviceSynchronize();
	}

	
	size_t index = d_nodes.size() - 1;

	ForwardPassEnd<<<1, 10>>> (d_nodes.at(index - 1), layer.at(index - 1).NodeCount(),
							   d_nodes.at(index), layer.at(index).NodeCount(),
							   d_connections.at(index - 1), connectionHandler.at(index - 1).ConnectionCount(),
							   outputs.at(index - 1), outputs.at(index));
	cudaDeviceSynchronize();
}

void Backpropagation(const vector<Layer>& layer, const vector<ConnectionHandler>& connectionHandler, vector<Node*>& d_nodes, vector<double*>& d_roc_nodes, vector<double*>& d_connections, const vector<double*>& outputs, uint8_t* label)
{
	size_t index = layer.size() - 1;

	//Biases
	Improve_OutputNodes_Bias<<<1, layer.at(index).NodeCount()>>>(d_nodes.at(index), layer.at(index).NodeCount(), d_roc_nodes.at(index), outputs.at(index), label);
	cudaDeviceSynchronize();

	for (size_t i = index - 1; i > 0; i--)
	{
		Improve_HiddenNodes_Bias<<<1, layer.at(i).NodeCount()>>>(d_nodes.at(i), d_nodes.at(i + 1), layer.at(i + 1).NodeCount(),
																 d_roc_nodes.at(i), d_roc_nodes.at(i + 1), d_connections.at(i), outputs.at(i));
		cudaDeviceSynchronize();
	}

	//Weights

}

void NeuralNetwork::Train(string features_path, string target_path)
{
	//Data Reading
	uint8_t* pixels = nullptr;
	uint8_t* labels = nullptr;

	DataReading(features_path, target_path, &pixels, &labels);

	//Nodes
	vector<Node*> d_nodes{};
	ReadNodes(this->layers, d_nodes);

	vector<double*> d_roc_nodes{}; //roc := rate of change
	Create_ROCs_of_Nodes(this->layers, d_roc_nodes);

	//Connections
	vector<double*> d_connections{};
	ReadConnections(this->connection_handlers, d_connections);
	
	//Ouputs
	vector<double*> outputs{};
	for (size_t i = 0; i < this->layers.size(); i++)
	{
		outputs.push_back(nullptr);

		cudaMalloc(&outputs[i], this->layers.at(i).NodeCount() * sizeof(double));
	}

	//Forward Pass & Backpropagation
	for (size_t i = 0; i < 1; i++)
	{
		ForwardPass(this->layers, this->connection_handlers, d_nodes, d_connections, outputs, pixels + 784 * i);

		//Backpropation
		Backpropagation(this->layers, this->connection_handlers, d_nodes, d_roc_nodes, d_connections, outputs, labels + i);
	}
	
	//Test (Temp)
	Print<<<1, 1 >>> (d_roc_nodes.at(2), 64);
	cudaDeviceSynchronize();
	PrintConnection<<<1, 1 >>> (pixels);
	cudaDeviceSynchronize();

	//Free
	cudaFree(pixels);
	cudaFree(labels);

	for (int i = 0; i < this->layers.size(); i++)
	{
		cudaFree(d_nodes[i]);
	}

	for (int i = 0; i < this->layers.size(); i++)
	{
		cudaFree(d_roc_nodes[i]);
	}

	for (int i = 0; i < this->connection_handlers.size(); i++)
	{
		cudaFree(d_connections[i]);
	}

	for (int i = 0; i < this->layers.size(); i++)
	{
		cudaFree(outputs[i]);
	}
	//
}