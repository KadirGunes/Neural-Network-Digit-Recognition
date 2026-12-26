#pragma once

#include <iostream>
#include <vector>
#include <array>
#include <random>
#include <algorithm>

#include <cuda_runtime.h>

#include "DataStorage.h"

using namespace std;

namespace Neural_Network
{
	//Activation Funcs
	typedef double (*activation_func) (double);

	double Relu(double x);
	double Normalize(double x);

	class Layer;

	class ConnectionHandler //Complete Connection
	{
	public:
		ConnectionHandler(Layer& first_layer, Layer& second_layer);
	
		size_t ConnectionCount() const;
		
		//GPU
		double* ConnectionsData();

	private:
		vector<double> connections;
	};
	
	//
	struct Node
	{
		double bias;
		activation_func act_func;


		Node(activation_func act_func);
		Node(activation_func act_func, double bias);
	};
	
	class Layer
	{
	public:
		Layer(size_t nodeCount, activation_func act_func);
		Layer(size_t nodeCount, activation_func act_func, double bias);
	
		void SetConnectionHandler(ConnectionHandler* conn_handler);

		Node GetNode(size_t index) const;

		size_t NodeCount() const;

		//GPU
		Node* GetNodesData();

	private:
		vector<Node> nodes;
		ConnectionHandler* connectionHandler;
	};
	
	//
	class NeuralNetwork
	{
	public:
		NeuralNetwork(vector<size_t> layer_sizes, vector<activation_func> act_func_per_layer);


		//GPU-Side
		void Train(string train_features_path, string train_target_path, string test_features_path, string test_target_path);

	private:
		vector<Layer> layers;
		vector<ConnectionHandler> connection_handlers;
	};

	//Random
	class Random
	{
	public:
		static Random& GetInstance();

		double RandomDouble(); // [-1, 1]

	private:
		Random();

		mt19937 gen;
		uniform_real_distribution<double> rand;
	};
}