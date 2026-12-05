#include "NeuralNetwork.h"

using namespace Neural_Network;

//Activation Functions
double Neural_Network::Relu(double x)
{
	return (x > 0) ? x : 0;
}


//Neural Network
NeuralNetwork::NeuralNetwork(vector<size_t> layer_sizes)
{
	vector<Layer> layers{};
	vector<ConnectionHandler> connectionHandlers{};

	//
	for (auto size : layer_sizes)
	{
		layers.push_back(Layer{size});
	}

	for (size_t i = 0; i < layers.size() - 1; i++)
	{
		connectionHandlers.push_back(ConnectionHandler{layers.at(i), layers.at(i + 1)});
	}

	this->layers = move(layers);
	this->connection_handlers = move(connectionHandlers);
}


//Connection & ConnectionHandler
Connection::Connection(unsigned int first_node, unsigned int second_node) : nodes{first_node, second_node}
{
	this->weight = Random::GetInstance().RandomDouble();
}

ConnectionHandler::ConnectionHandler(Layer& first_layer, Layer& second_layer)
{
	vector<Connection> connections{};

	for (size_t i = 0; i < first_layer.NodeCount(); i++)
		for (size_t j = 0; j < second_layer.NodeCount(); j++)
		{
			connections.push_back(Connection{first_layer.GetNodeID(i), second_layer.GetNodeID(j)});
		}

	this->connections = move(connections);
}


//Node
Node::Node(activation_func act_func)
{
	this->ID = IDHandler::GetInstance().GetID();
	this->bias = Random::GetInstance().RandomDouble();
	this->act_func = act_func;
}

Node::Node() : Node(nullptr) {}


//Layer
Layer::Layer(size_t nodeCount)
{
	vector<Node> nodes{};

	for (size_t i = 0; i < nodeCount; i++)
	{
		nodes.push_back({Node{Relu}});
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

inline unsigned int Layer::GetNodeID(size_t index) const
{
	return this->nodes.at(index).ID;
}

inline size_t Layer::NodeCount() const
{
	return this->nodes.size();
}


//ID Handler
IDHandler& IDHandler::GetInstance()
{
	static IDHandler id_handler;

	return id_handler;
}

unsigned int IDHandler::GetID()
{
	unsigned int id = 0;

	//If all possible id values is owned then program doesn't break fix it later
	do
	{
		if ( !(find(this->owned_ids.begin(), this->owned_ids.end(), id) != this->owned_ids.end()) )
		{
			this->owned_ids.push_back(id);

			return id;
		}

		id++;

	} while (true);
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