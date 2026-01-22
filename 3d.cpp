#include "glad/glad.h"
#include <GLFW/glfw3.h>
#include "camera.h"
#include "shader_s.h"
#include <iostream>
#include <vector>
#include <math.h>
#include <glm/glm.hpp>
#include <stddef.h>
#include <chrono>
#include <memory>
#include <glm/gtc/matrix_transform.hpp>

void framebuffer_size_callback(GLFWwindow* window, int width, int height);
void mouse_callback(GLFWwindow* window, double xpos, double ypos);
void scroll_callback(GLFWwindow* window, double xoffset, double yoffset);
void processInput(GLFWwindow *window);

void createVAOVBOEBO(unsigned int& VAO, unsigned int& VBO, unsigned int& EBO, std::vector<float> vertices, std::vector<unsigned int> indices);
void createVAOVBO(unsigned int& VAO, unsigned int& VBO, std::vector<float> vertices);
void createGridVAOVBOEBO(unsigned int& VAO, unsigned int& VBO, unsigned int& EBO, std::vector<float> vertices, std::vector<unsigned int> indices);
void generateGridVertices(int N, std::vector<float> &vertices, std::vector<unsigned int> &indices);


unsigned int SCR_WIDTH = 1920;
unsigned int SCR_HEIGHT = 1080;

Camera camera(glm::vec3(0.0f, 3.0f, 3.0f));
float lastX = SCR_WIDTH / 2.0f;
float lastY = SCR_HEIGHT / 2.0f;
bool firstMouse = true;

const double G = 1.0f;
const int MAX_TRAILS_SIZE = 300;

int stackCount = 64;
int sectorCount = 64;
float deltaTime = 0.0f;

class Body {
    public:
    double mass;
    float radius;
    glm::vec3 velocity;
    glm::vec3 position;
    glm::vec3 color;

    std::vector<unsigned int> indices;
    std::vector<float> trails;

    unsigned int VAO, VBO, EBO, tVAO, tVBO;

    Body(double mass, float radius, glm::vec3 position, glm::vec3 velocity, glm::vec3 color) {
        this->mass = mass;
        this->radius = radius;
        this->position = position;
        this->velocity = velocity;
        this->color = color;

        auto vertices = Draw();
        indices = getIndices();

        createVAOVBOEBO(VAO, VBO, EBO, vertices, indices);

        trails.insert(trails.end(), {position.x, position.y, position.z});
        createVAOVBO(tVAO, tVBO, trails);
    }

    std::vector<float> Draw() {
        std::vector<float> vertices;
        float sectorStep = 2 * M_PI / sectorCount;
        float stackStep = M_PI / stackCount;
        float sectorAngle, stackAngle;

        float x, y, z, xy;
        float nx, ny, nz, lengthInv = 1.0f / radius;

        for(int i = 0; i <= stackCount; ++i)
        {
            stackAngle = M_PI / 2 - i * stackStep;        // starting from pi/2 to -pi/2
            xy = radius * cosf(stackAngle);             // r * cos(u)
            z = position.z + radius * sinf(stackAngle);              // r * sin(u)

            for(int j = 0; j <= sectorCount; ++j)
            {
                sectorAngle = j * sectorStep;           // starting from 0 to 2pi

                // vertex position (x, y, z)
                x = position.x + xy * cosf(sectorAngle);             // r * cos(u) * cos(v)
                y = position.y + xy * sinf(sectorAngle);             // r * cos(u) * sin(v)
                vertices.push_back(x);
                vertices.push_back(y);
                vertices.push_back(z);

                // normals
                nx = x * lengthInv;
                ny = y * lengthInv;
                nz = z * lengthInv;
                vertices.push_back(nx);
                vertices.push_back(ny);
                vertices.push_back(nz);
            }
        }

        return vertices;
    }

    std::vector<unsigned int> getIndices() {
        std::vector<unsigned int> indices;
        int k1, k2;
        for(int i = 0; i < stackCount; ++i)
        {
            k1 = i * (sectorCount + 1);
            k2 = k1 + sectorCount + 1;

            for(int j = 0; j < sectorCount; ++j, ++k1, ++k2)
            {
                if(i != 0)
                {
                    indices.push_back(k1);
                    indices.push_back(k2);
                    indices.push_back(k1 + 1);
                }

                if(i != (stackCount-1))
                {
                    indices.push_back(k1 + 1);
                    indices.push_back(k2);
                    indices.push_back(k2 + 1);
                }
            }
        }
        return indices;
    }

    void Update() {
        std::vector<float> vertices;
        vertices = Draw();

        glBindVertexArray(VAO);
        glBindBuffer(GL_ARRAY_BUFFER, VBO);
        glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_DYNAMIC_DRAW);

        trails.insert(trails.end(), {position.x, position.y, position.z});
        if(trails.size() >= MAX_TRAILS_SIZE)
            trails.erase(trails.begin(), trails.begin() + 3);
        glBindVertexArray(tVAO);
        glBindBuffer(GL_ARRAY_BUFFER, tVBO);
        glBufferData(GL_ARRAY_BUFFER, trails.size() * sizeof(float), trails.data(), GL_DYNAMIC_DRAW);
    }
};

int main()
{
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(SCR_WIDTH, SCR_HEIGHT, "Gravity Simulation", NULL, NULL);
    if (window == NULL)
    {
        std::cout << "Failed to create GLFW window" << std::endl;
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);

    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cout << "Failed to initialize GLAD" << std::endl;
        return -1;
    }

    glEnable(GL_DEPTH_TEST);
    
    Shader ourShader("shaders/shader3d.vs", "shaders/shader3d.fs");
    Shader gridShader("shaders/gridshader.vs", "shaders/shader.fs");
    Shader trailShader("shaders/shader3d.vs", "shaders/shader.fs");

    std::vector<float> gridVertices;
    std::vector<unsigned int> gridIndices;
    unsigned int gVAO, gVBO, gEBO;
    generateGridVertices(8, gridVertices, gridIndices);
    createGridVAOVBOEBO(gVAO, gVBO, gEBO, gridVertices, gridIndices);

    std::vector<Body> bodies;

    bodies.push_back(Body(1.0, 0.08, glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(-0.93240737,  -0.86473146, 0.923f), glm::vec3(0.0f, 1.0f, 0.0f)));
    bodies.push_back(Body(1.0, 0.08, glm::vec3(-0.97000436,  0.24308753, 0), glm::vec3(0.466203685,  0.43236573, 0.0f), glm::vec3(1.0f, 0.0f, 0.0f)));
    bodies.push_back(Body(1.0, 0.08, glm::vec3(0.97000436,  -0.24308753, 0), glm::vec3(0.466203685,  0.43236573, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f)));



    while (!glfwWindowShouldClose(window))
    {
        static auto lastTime = std::chrono::high_resolution_clock::now();
        auto currentTime = std::chrono::high_resolution_clock::now();
        deltaTime = std::chrono::duration<float>(currentTime - lastTime).count();
        lastTime = currentTime;

        processInput(window);

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glm::mat4 projection = glm::perspective(glm::radians(camera.Zoom), (float)SCR_WIDTH / (float)SCR_HEIGHT, 0.1f, 100.0f);
        glm::mat4 view = camera.GetViewMatrix();
        glm::mat4 model = glm::mat4(1.0f);

        gridShader.use();
        gridShader.setVec3("color", glm::vec3(0.8f, 0.8f, 0.8f));
        glBindVertexArray(gVAO);
        glDrawElements(
            GL_LINES,
            gridIndices.size(),        
            GL_UNSIGNED_INT,
        0
        );

        gridShader.setMat4("projection", projection);
        gridShader.setMat4("view", view);
        gridShader.setMat4("model", model);

        ourShader.use();
        ourShader.setMat4("projection", projection);
        ourShader.setMat4("view", view);
        ourShader.setMat4("model", model);

        ourShader.setVec3("lightPosition", glm::vec3(5.2f, 3.0f, 30.0f));
        ourShader.setVec3("lightColor", glm::vec3(1.0f, 1.0f, 1.0f));
        ourShader.setVec3("viewPosition", camera.Position);

        std::vector<glm::vec3> accelerations(bodies.size());
        for (int i=0; i<bodies.size(); i++) {
            glm::dvec3 totalForce(0);
            for (int j = 0; j<bodies.size(); j++) {
                if(i==j) continue;  
                double dx = bodies[j].position.x - bodies[i].position.x;
                double dy = bodies[j].position.y - bodies[i].position.y;
                double dz = bodies[j].position.z - bodies[i].position.z;

                double r = sqrt(dx*dx + dy*dy +dz*dz);

                double force = (G * bodies[i].mass * bodies[j].mass) / (r*r);

                totalForce.x += force * (dx / r);
                totalForce.y += force * (dy / r);
                totalForce.z += force * (dz / r);
            }

            accelerations[i] = totalForce / bodies[i].mass;
        }

        for(int i = 0; i<bodies.size(); i++) {
            bodies[i].velocity += accelerations[i] * deltaTime;
            bodies[i].position += bodies[i].velocity * deltaTime;
            ourShader.setVec3("objectColor", bodies[i].color);

            bodies[i].Update();
            glBindVertexArray(bodies[i].VAO);
            glDrawElements(
                GL_TRIANGLES,
                bodies[i].indices.size(),
                GL_UNSIGNED_INT,
                0
            );

            trailShader.use();
            trailShader.setMat4("projection", projection);
            trailShader.setMat4("view", view);
            trailShader.setMat4("model", model);
            glBindVertexArray(bodies[i].tVAO);
            trailShader.setVec3("color", bodies[i].color);
            glLineWidth(3.0f);
            glEnable(GL_LINE_SMOOTH);
            glHint(GL_LINE_SMOOTH_HINT, GL_NICEST);
            glEnable(GL_BLEND);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDrawArrays(GL_LINE_STRIP, 0, bodies[i].trails.size()/3);
        }
        
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    for (int i=0; i<bodies.size(); i++) {
        glDeleteVertexArrays(1, &bodies[i].VAO);
        glDeleteBuffers(1, &bodies[i].VBO);
        glDeleteBuffers(1, &bodies[i].EBO);

        glDeleteVertexArrays(1, &bodies[i].tVAO);
        glDeleteBuffers(1, &bodies[i].tVBO);
    }

    glDeleteVertexArrays(1, &gVAO);
    glDeleteBuffers(1, &gVBO);
    glDeleteBuffers(1, &gEBO);

    glfwTerminate();
    return 0;
}

void processInput(GLFWwindow *window)
{
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        camera.ProcessKeyboard(FORWARD, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        camera.ProcessKeyboard(BACKWARD, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        camera.ProcessKeyboard(LEFT, deltaTime);
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        camera.ProcessKeyboard(RIGHT, deltaTime);
}

void framebuffer_size_callback(GLFWwindow* window, int width, int height)
{
    SCR_WIDTH = width;
    SCR_HEIGHT = height;
    glViewport(0, 0, width, height);
}


void mouse_callback(GLFWwindow* window, double xposIn, double yposIn)
{
    float xpos = static_cast<float>(xposIn);
    float ypos = static_cast<float>(yposIn);

    if (firstMouse)
    {
        lastX = xpos;
        lastY = ypos;
        firstMouse = false;
    }

    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos;

    lastX = xpos;
    lastY = ypos;

    camera.ProcessMouseMovement(xoffset, yoffset);
}

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset)
{
    camera.ProcessMouseScroll(static_cast<float>(yoffset));
}

void createVAOVBOEBO(unsigned int& VAO, unsigned int& VBO, unsigned int& EBO, std::vector<float> vertices, std::vector<unsigned int> indices) {
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &EBO);

    glBindVertexArray(VAO);
    
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size()*sizeof(float), vertices.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size()*sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);
}

void createGridVAOVBOEBO(unsigned int& VAO, unsigned int& VBO, unsigned int& EBO, std::vector<float> vertices, std::vector<unsigned int> indices) {
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &EBO);

    glBindVertexArray(VAO);
    
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size()*sizeof(float), vertices.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size()*sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);
}

void createVAOVBO(unsigned int& VAO, unsigned int& VBO, std::vector<float> vertices) {
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glBindVertexArray(VAO);

    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size()*sizeof(float), vertices.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
}

void generateGridVertices(int N, std::vector<float> &vertices, std::vector<unsigned int> &indices) {
    for (int j = 0; j <= N; ++j) {
        for (int i = 0; i <= N; ++i) {
            float x = (float)i - N/2.0f; // Center the grid at the origin
            float y = 0.0f; // Assuming a flat grid on the XZ plane
            float z = (float)j - N/2.0f;
            vertices.insert(vertices.end(), {x, y, z});
        }
    }

    // Generate indices for horizontal lines
    for (int j = 0; j <= N; ++j) {
        for (int i = 0; i < N; ++i) {
            int rowStart = j * (N + 1);
            indices.push_back(rowStart + i);
            indices.push_back(rowStart + i + 1);
        }
    }

    // Generate indices for vertical lines
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i <= N; ++i) {
            int row1 = j * (N + 1);
            int row2 = (j + 1) * (N + 1);
            indices.push_back(row1 + i);
            indices.push_back(row2 + i);
        }
    }
}