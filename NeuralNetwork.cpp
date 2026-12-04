#include "NeuralNetwork.h"

using namespace Neural_Network;

//Connection & ConnectionHandler
Connection::Connection(unsigned int first_node, unsigned int second_node) : nodes{first_node, second_node}
{
	this->weight = 0; //randomize
}

//Node
Node::Node(activation_func act_func)
{
	this->ID = IDHandler::GetInstance().GetID();
	this->bias = 0; //randomize
	this->act_func = act_func;
}

Node::Node() : Node(nullptr) {}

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