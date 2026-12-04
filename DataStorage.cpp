#include "DataStorage.h"

//Image Data
ImageData::ImageData(size_t image_size, uint8_t label)
{
	this->label = label;
	this->image_size = image_size;

	this->raw_data = new uint8_t[image_size]{};
}

uint8_t& ImageData::at(size_t index)
{
	if (index >= this->image_size)
		cout << "(ImageData) Overflow has accured.";
		//throw

	return this->raw_data[index];
}

void ImageData::FreeData()
{
	delete this->raw_data;
}

//
int IDX_Read_Int32(fstream& file)
{
	unsigned char bytes[4] = {};

	file.read(reinterpret_cast<char*>(bytes), sizeof(bytes));

	return bytes[0] << 24 | bytes[1] << 16 | bytes[2] << 8 | bytes[3];
}

//Note. To Read raw data use a one big container for it then assing and delete 
vector<ImageData> Read_DataSet(string dataPath, string labelPath)
{
	fstream dataFile(dataPath, ios::in | ios::binary);
	fstream labelFile(labelPath, ios::in | ios::binary);

	//Headers 

	//dataFile Head
	unsigned char df_head[4] = {};

	dataFile.read(reinterpret_cast<char*>(df_head), sizeof(df_head));

	//dataFile Dimensions
	int* df_dim = new int[df_head[3]]{};

	for (int i = 0; i < df_head[3]; i++)
	{
		df_dim[i] = IDX_Read_Int32(dataFile);
	}

	//labelFile Head
	unsigned char lf_head[4] = {};

	labelFile.read(reinterpret_cast<char*>(lf_head), sizeof(lf_head));

	//labelFile Dimensions
	int* lf_dim = new int[lf_head[3]];

	for (int i = 0; i < lf_head[3]; i++)
	{
		lf_dim[i] = IDX_Read_Int32(labelFile);
	}

	//Check, number of items are equal for two idx

	vector<ImageData> test = {};

	for (int i = 0; i < df_dim[0]; i++)
	{
		ImageData img(28 * 28, 0);

		unsigned char val;

		//Read Image Data
		for (int j = 0; j < (28*28); j++)
		{	
			dataFile.read(reinterpret_cast<char*>(&val), sizeof(unsigned char));

			img.at(j) = val;
		}

		//Read Label Data
		labelFile.read(reinterpret_cast<char*>(&val), sizeof(unsigned char));

		img.label = val;


		test.push_back(img);
	}

	//Use Move
	return test;
}