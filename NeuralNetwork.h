#pragma once

#include <iostream>
#include <vector>
#include <array>
#include <random>
#include <algorithm>

#include <cuda_runtime.h>

using namespace std;

namespace Neural_Network
{
	//Activation Funcs
	typedef double (*activation_func) (double);

	double Relu(double x);

	//
	struct Connection
	{
		Connection(unsigned int first_node, unsigned int second_node);

		unsigned int nodes[2];
		double weight;
	};
	
	class Layer;

	class ConnectionHandler //Complete Connection
	{
	public:
		ConnectionHandler(Layer& first_layer, Layer& second_layer);
	
	private:
		vector<Connection> connections;
	};
	
	//
	struct Node
	{
		unsigned int ID;
		double bias;

		Node();
		Node(activation_func act_func);
	
	private:
		activation_func act_func;
	};
	
	class Layer
	{
	public:
		Layer(size_t nodeCount);
	
		void SetConnectionHandler(ConnectionHandler* conn_handler);

		unsigned int GetNodeID(size_t index) const;

		size_t NodeCount() const;
	private:
		vector<Node> nodes;
		ConnectionHandler* connectionHandler;
	};
	
	//
	class NeuralNetwork
	{
	public:
		NeuralNetwork(vector<size_t> layer_sizes);

	private:
		vector<Layer> layers;
		vector<ConnectionHandler> connection_handlers;
	};

	//ID Handler

	//add feature to free owned ones
	class IDHandler
	{
	public:
		static IDHandler& GetInstance();

		unsigned int GetID();

	private:
		vector<unsigned int> owned_ids{};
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

void LaunchPrintConnection(Neural_Network::Connection* c_vec);