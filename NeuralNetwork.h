#pragma once

#include <iostream>
#include <vector>
#include <random>
#include <algorithm>

using namespace std;

namespace Neural_Network
{
	//Definitions
	typedef double (*activation_func) (double);

	//
	struct Connection
	{
		Connection(unsigned int first_node, unsigned int second_node);

		unsigned int nodes[2];
		double weight;
	};
	
	class ConnectionHandler
	{
	public:
		ConnectionHandler();
	
	private:
		vector<Connection> connections;
	};
	
	//
	class Node
	{
	public:
		Node();
		Node(activation_func act_func);
	
	private:
		unsigned int ID;
		double bias;
	
		activation_func act_func;
	};
	
	class Layer
	{
	public:
		Layer();
	
	private:
		vector<Node> nodes;
		ConnectionHandler* ConnectionHandler;
	};
	
	//
	class NeuralNetwork
	{
	public:
		NeuralNetwork();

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

}