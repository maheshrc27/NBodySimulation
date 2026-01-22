CFLAGS = -std=c++17 -O2
LDFLAGS = glad/glad.c -lglfw -ldl -lpthread -lwayland-client -lwayland-cursor -lwayland-egl

NBodySimulation: main.cpp
	g++ $(CFLAGS) -o NBodySimulation main.cpp $(LDFLAGS)

NBodySimulation3D: 3d.cpp
	g++ $(CFLAGS) -o NBodySimulation3D 3d.cpp $(LDFLAGS)

test: NBodySimulation
	./NBodySimulation

3d: NBodySimulation3D
	./NBodySimulation3D