#include "NeuralNetwork.h"

using namespace Neural_Network;

//Activation Functions
double Neural_Network::Relu(double x)
{
	return (x > 0.0) ? x : 0.0;
}

double Neural_Network::Normalize(double x)
{
	return x / 255.0;
}

//Neural Network
NeuralNetwork::NeuralNetwork(vector<size_t> layer_sizes, vector<activation_func> act_func_per_layer)
{
	vector<Layer> layers{};
	vector<ConnectionHandler> connectionHandlers{};

	//
	for (size_t i = 0; i < layer_sizes.size(); i++)
	{
		layers.push_back(Layer{ layer_sizes.at(i), act_func_per_layer.at(i)});
	}

	for (size_t i = 0; i < layers.size() - 1; i++)
	{
		connectionHandlers.push_back(ConnectionHandler{layers.at(i), layers.at(i + 1)});
	}

	this->layers = move(layers);
	this->connection_handlers = move(connectionHandlers);
}


//Connection & ConnectionHandler
ConnectionHandler::ConnectionHandler(Layer& first_layer, Layer& second_layer)
{
	vector<double> connections{};

	for (size_t i = 0; i < first_layer.NodeCount(); i++)
		for (size_t j = 0; j < second_layer.NodeCount(); j++)
		{
			connections.push_back(Random::GetInstance().RandomDouble());
		}

	this->connections = move(connections);
}

double* ConnectionHandler::ConnectionsData()
{
	return this->connections.data();
}

size_t ConnectionHandler::ConnectionCount() const
{
	return this->connections.size();
}

//Node
Node::Node(activation_func act_func)
{
	this->bias = Random::GetInstance().RandomDouble();
	this->act_func = act_func;
}

Node::Node(activation_func act_func, double bias)
{
	this->bias = bias;
	this->act_func = act_func;
}


//Layer
Layer::Layer(size_t nodeCount, activation_func act_func, double bias)
{
	vector<Node> nodes{};

	for (size_t i = 0; i < nodeCount; i++)
	{
		nodes.push_back({Node{act_func, bias}});
	}

	this->nodes = move(nodes);
}

Layer::Layer(size_t nodeCount, activation_func act_func)
{
	vector<Node> nodes{};

	for (size_t i = 0; i < nodeCount; i++)
	{
		nodes.push_back({ Node{act_func} });
	}

	this->nodes = move(nodes);
}

void Layer::SetConnectionHandler(ConnectionHandler* conn_handler)
{
	if (conn_handler == NULL)
	{
		cout << "Connection Handler pointer is null\n";
		return;
	}

	this->connectionHandler = conn_handler;
}

inline Node Layer::GetNode(size_t index) const
{
	return this->nodes.at(index);
}

inline size_t Layer::NodeCount() const
{
	return this->nodes.size();
}

Node* Layer::GetNodesData()
{
	return this->nodes.data();
}

//Random
Random::Random()
{
	random_device rd;

	this->gen = mt19937{ rd() };
	this->rand = uniform_real_distribution<double>{ -1.0, 1.0 };
}

Random& Random::GetInstance()
{
	static Random r;

	return r;
}

double Random::RandomDouble()
{
	return this->rand(this->gen);
}