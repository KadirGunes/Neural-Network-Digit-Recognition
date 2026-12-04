#pragma once

#include <iostream>
#include <vector>
#include <fstream>

using namespace std;

struct ImageData
{
	ImageData(size_t image_size, uint8_t label);

	uint8_t& at(size_t index);

	void FreeData();

	size_t image_size;
	uint8_t* raw_data = nullptr; //Data being held row by row
	uint8_t label;
};

//Functions to read data set files
vector<ImageData> Read_DataSet(string dataPath, string labelPath);

//Helper Funcs
int IDX_Read_Int32(fstream& file);