#include "glad/glad.h"
#include <GLFW/glfw3.h>
#include <iostream>
#include <glm/glm.hpp>
#include <math.h>
#include "shader_s.h"

int SCR_WIDTH = 1920;
int SCR_HEIGHT = 1080;

const int segments = 64;
const float G = 1.0f;

const int MAX_TRAILS_SIZE = 300;

void createVBOVAO(unsigned int& VAO, unsigned int& VBO, std::vector<float> vertices);
void framebuffer_size_callback(GLFWwindow *window, int width, int height);

class Body {
    public:
    float radius;
    double mass;
    glm::dvec3 velocity;
    glm::dvec3 acceleration;
    glm::vec3 color;
    glm::vec3 position;

    std::vector<float> trails;

    unsigned int VAO, VBO;
    unsigned int tVAO, tVBO;

    Body(double mass, float radius, glm::vec3 position, glm::vec3 velocity, glm::vec3 color) {
        this->mass = mass;
        this->radius = radius;
        this->position = position;
        this->velocity = velocity;
        this->acceleration = glm::dvec3(0);
        this->color = color;

        std::vector<float> vertices = Draw();
        createVBOVAO(VAO, VBO, vertices);

        trails.insert(trails.end(), {position.x, position.y, position.z});
        createVBOVAO(tVAO, tVBO, trails);
    }

    std::vector<float> Draw() {
        std::vector<float> vertices;

        vertices.insert(vertices.end(), {position.x, position.y, position.z});

        for(int i=0; i<=segments; i++) {
            float theta = 2.0f * M_PI * i/segments;
            vertices.push_back(position.x + radius*cos(theta));
            vertices.push_back(position.y + radius*sin(theta));
            vertices.push_back(position.z);
        }

        return vertices;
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

void computeAccelerations(std::vector<Body>& bodies)
{
    const double softening = 0.001;

    for (auto& b : bodies)
        b.acceleration = glm::dvec3(0.0);

    for (int i = 0; i < bodies.size(); i++)
    {
        for (int j = i + 1; j < bodies.size(); j++)
        {
            glm::dvec3 r =
                glm::dvec3(bodies[j].position) -
                glm::dvec3(bodies[i].position);

            double dist = glm::length(r) + softening;
            glm::dvec3 dir = r / dist;

            double force = G / (dist * dist);

            bodies[i].acceleration += dir * force;
            bodies[j].acceleration -= dir * force;
        }
    }
}

int main() {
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

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        std::cout << "Failed to initialize GLAD" << std::endl;
        return -1;
    }

    Shader shader("shaders/shader.vs", "shaders/shader.fs");


    std::vector<Body> bodies;
    bodies.push_back(Body(1.0, 0.08, glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(-0.93240737,  -0.86473146, 0), glm::vec3(0.0f, 1.0f, 0.0f)));
    bodies.push_back(Body(1.0, 0.08, glm::vec3(-0.97000436,  0.24308753, 0), glm::vec3(0.466203685,  0.43236573, 0), glm::vec3(1.0f, 0.0f, 0.0f)));
    bodies.push_back(Body(1.0, 0.08, glm::vec3(0.97000436,  -0.24308753, 0), glm::vec3(0.466203685,  0.43236573, 0), glm::vec3(0.0f, 0.0f, 1.0f)));

    computeAccelerations(bodies);

    double deltaTime = 0.0f;
    float lastFrame = 0.0f;

    while (!glfwWindowShouldClose(window)) {

        float currentFrame = glfwGetTime();
        deltaTime = currentFrame - lastFrame;
        deltaTime = glm::min(deltaTime, 0.01);
        lastFrame = currentFrame;

        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        int W, H;
        glfwGetFramebufferSize(window, &W, &H);

        float aspect = (float)W/(float)H;

        glm::mat4 projection = glm::ortho(
            -aspect, aspect,
            -1.0f, 1.0f,
            -1.0f, 1.0f
        );

        shader.use();
        shader.setMat4("projection", projection);

        std::vector<glm::dvec3> accelerations(bodies.size());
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


// --- Velocity Verlet Step ---

// 1. Update positions
for (auto& b : bodies)
{
    b.position += b.velocity * deltaTime
                + 0.5 * b.acceleration * deltaTime * deltaTime;
}

// 2. Store old accelerations
std::vector<glm::dvec3> oldAcc(bodies.size());
for (int i = 0; i < bodies.size(); i++)
    oldAcc[i] = bodies[i].acceleration;

// 3. Recompute accelerations at new positions
computeAccelerations(bodies);

// 4. Update velocities
for (int i = 0; i < bodies.size(); i++)
{
    bodies[i].velocity +=
        0.5 * (oldAcc[i] + bodies[i].acceleration) * deltaTime;
}


        for(int i=0; i<bodies.size(); i++) {

            bodies[i].Update();

            glBindVertexArray(bodies[i].VAO);
            shader.setVec3("color", bodies[i].color);
            glDrawArrays(GL_TRIANGLE_FAN, 0, segments+2);

            glBindVertexArray(bodies[i].tVAO);
            shader.setVec3("color", bodies[i].color);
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

    for (int i =0; i<bodies.size(); i++) {
        glDeleteVertexArrays(1, &bodies[i].VAO);
        glDeleteBuffers(1, &bodies[i].VBO);
        glDeleteVertexArrays(1, &bodies[i].tVAO);
        glDeleteBuffers(1, &bodies[i].tVBO);
    }

    glfwTerminate();
    return 0;
}

void createVBOVAO(unsigned int& VAO, unsigned int& VBO, std::vector<float> vertices) {
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glBindVertexArray(VAO);

    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size()*sizeof(float), vertices.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
}

void framebuffer_size_callback(GLFWwindow *window, int width, int height) {
    SCR_WIDTH = width;
    SCR_HEIGHT = height;
    glViewport(0, 0, width, height);
}