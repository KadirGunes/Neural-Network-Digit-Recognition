#include <iostream>

#include "SDL.h"

#undef main

using namespace std;

int main()
{
	// Pointers to our window and surface
	SDL_Window* window = NULL;
	SDL_Renderer* renderer = NULL;

	// Create our window
	window = SDL_CreateWindow("Test", SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED, 512, 512, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);

	// Make sure creating the window succeeded
	if (!window) {
		cout << "Error creating window: " << SDL_GetError() << endl;

		return 1;
	}

	renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
	if (renderer == NULL)
	{
		printf("The renderer could not be created: %s\n", SDL_GetError());
		return 0;
	}
	
	//
	SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);

	bool running = true;
	while (running) {
		SDL_Event e;
		while (SDL_PollEvent(&e)) {
			if (e.type == SDL_QUIT) running = false;
		}

		SDL_RenderClear(renderer);


		SDL_RenderPresent(renderer);
	}

	// Quit SDL
	SDL_DestroyWindow(window);
	SDL_Quit();

	return 0;
}