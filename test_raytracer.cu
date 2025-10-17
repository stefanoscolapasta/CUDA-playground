// Standard library includes FIRST
#include <iostream>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

// CRITICAL: Include order matters!
// GLEW must be included BEFORE any OpenGL headers (including cuda_gl_interop.h and GLFW)
#include <GL/glew.h>

// Now safe to include CUDA GL interop
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

// Simple 3D vector struct
struct Vec3 {
    float x, y, z;
    
    __host__ __device__ Vec3(float x = 0, float y = 0, float z = 0) 
        : x(x), y(y), z(z) {}
    
    __host__ __device__ Vec3 operator+(const Vec3& v) const {
        return Vec3(x + v.x, y + v.y, z + v.z);
    }
    
    __host__ __device__ Vec3 operator-(const Vec3& v) const {
        return Vec3(x - v.x, y - v.y, z - v.z);
    }
    
    __host__ __device__ Vec3 operator*(float t) const {
        return Vec3(x * t, y * t, z * t);
    }
    
    __host__ __device__ float dot(const Vec3& v) const {
        return x * v.x + y * v.y + z * v.z;
    }
    
    __host__ __device__ Vec3 cross(const Vec3& v) const {
        return Vec3(
            y * v.z - z * v.y,
            z * v.x - x * v.z,
            x * v.y - y * v.x
        );
    }
    
    __host__ __device__ float length() const {
        return sqrtf(x * x + y * y + z * z);
    }
    
    __host__ __device__ Vec3 normalize() const {
        float len = length();
        return Vec3(x / len, y / len, z / len);
    }
};

// Ray structure
struct Ray {
    Vec3 origin;
    Vec3 direction;
    
    __device__ Ray(const Vec3& o, const Vec3& d) 
        : origin(o), direction(d) {}
    
    __device__ Vec3 at(float t) const {
        return origin + direction * t;
    }
};

// Triangle structure
struct Triangle {
    Vec3 v0, v1, v2;
    Vec3 normal;
    Vec3 color;
    
    __host__ __device__ Triangle() : v0(), v1(), v2(), normal(), color() {}
    
    __host__ __device__ Triangle(const Vec3& v0, const Vec3& v1, const Vec3& v2, const Vec3& col)
        : v0(v0), v1(v1), v2(v2), color(col) {
        // Calculate face normal
        Vec3 edge1 = v1 - v0;
        Vec3 edge2 = v2 - v0;
        normal = edge1.cross(edge2).normalize();
    }
};

// Sphere structure
struct Sphere {
    Vec3 center;
    float radius;
    Vec3 color;
    
    __host__ __device__ Sphere(const Vec3& c, float r, const Vec3& col)
        : center(c), radius(r), color(col) {}
};

// Camera structure
struct Camera {
    Vec3 origin;
    Vec3 lowerLeftCorner;
    Vec3 horizontal;
    Vec3 vertical;
};

// Moller-Trumbore ray-triangle intersection
__device__ bool intersectTriangle(const Ray& ray, const Triangle& tri,
                                  float tMin, float tMax, float& t, Vec3& normal) {
    const float EPSILON = 0.0000001f;
    
    Vec3 edge1 = tri.v1 - tri.v0;
    Vec3 edge2 = tri.v2 - tri.v0;
    Vec3 h = ray.direction.cross(edge2);
    float a = edge1.dot(h);
    
    if (a > -EPSILON && a < EPSILON)
        return false;
    
    float f = 1.0f / a;
    Vec3 s = ray.origin - tri.v0;
    float u = f * s.dot(h);
    
    if (u < 0.0f || u > 1.0f)
        return false;
    
    Vec3 q = s.cross(edge1);
    float v = f * ray.direction.dot(q);
    
    if (v < 0.0f || u + v > 1.0f)
        return false;
    
    t = f * edge2.dot(q);
    
    if (t < tMin || t > tMax)
        return false;
    
    normal = tri.normal;
    return true;
}

// Ray-sphere intersection
__device__ bool intersectSphere(const Ray& ray, const Sphere& sphere, 
                                float tMin, float tMax, float& t, Vec3& normal) {
    Vec3 oc = ray.origin - sphere.center;
    float a = ray.direction.dot(ray.direction);
    float b = 2.0f * oc.dot(ray.direction);
    float c = oc.dot(oc) - sphere.radius * sphere.radius;
    float discriminant = b * b - 4 * a * c;
    
    if (discriminant < 0) return false;
    
    float sqrtd = sqrtf(discriminant);
    float root = (-b - sqrtd) / (2.0f * a);
    
    if (root < tMin || root > tMax) {
        root = (-b + sqrtd) / (2.0f * a);
        if (root < tMin || root > tMax)
            return false;
    }
    
    t = root;
    Vec3 hitPoint = ray.at(t);
    normal = (hitPoint - sphere.center).normalize();
    return true;
}

// Main ray tracing kernel
__global__ void raytraceKernel(uchar4* outputBuffer, int width, int height,
                               Sphere* spheres, int numSpheres,
                               Triangle* triangles, int numTriangles,
                               Camera camera) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    // Calculate ray direction for this pixel
    float u = float(x) / float(width - 1);
    float v = float(y) / float(height - 1);
    
    Vec3 rayDir = (camera.lowerLeftCorner + camera.horizontal * u + 
                   camera.vertical * v - camera.origin).normalize();
    Ray ray(camera.origin, rayDir);
    
    // Trace ray
    Vec3 color(0.5f, 0.7f, 1.0f); // Sky color (default)
    float closestT = 1e30f;
    Vec3 hitNormal;
    Vec3 hitColor;
    
    // Check sphere intersections
    for (int i = 0; i < numSpheres; i++) {
        float t;
        Vec3 normal;
        if (intersectSphere(ray, spheres[i], 0.001f, closestT, t, normal)) {
            closestT = t;
            hitNormal = normal;
            hitColor = spheres[i].color;
        }
    }
    
    // Check triangle intersections
    for (int i = 0; i < numTriangles; i++) {
        float t;
        Vec3 normal;
        if (intersectTriangle(ray, triangles[i], 0.001f, closestT, t, normal)) {
            closestT = t;
            hitNormal = normal;
            hitColor = triangles[i].color;
        }
    }
    
    // Shade the hit point
    if (closestT < 1e30f) {
        // Simple diffuse shading
        Vec3 lightDir = Vec3(1, 1, 1).normalize();
        float diffuse = fmaxf(0.0f, hitNormal.dot(lightDir));
        color = hitColor * (0.3f + 0.7f * diffuse); // ambient + diffuse
    }
    
    // Write to buffer (uchar4 = RGBA)
    int pixelIndex = y * width + x;
    outputBuffer[pixelIndex] = make_uchar4(
        (unsigned char)(fminf(color.x, 1.0f) * 255),
        (unsigned char)(fminf(color.y, 1.0f) * 255),
        (unsigned char)(fminf(color.z, 1.0f) * 255),
        255
    );
}

// OBJ Loader
struct Mesh {
    std::vector<Triangle> triangles;
};

bool loadOBJ(const char* filename, Mesh& mesh, const Vec3& color, const Vec3& scale = Vec3(1, 1, 1), const Vec3& offset = Vec3(0, 0, 0)) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open OBJ file: " << filename << "\n";
        return false;
    }
    
    std::vector<Vec3> vertices;
    std::string line;
    
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string prefix;
        iss >> prefix;
        
        if (prefix == "v") {
            // Vertex
            float x, y, z;
            iss >> x >> y >> z;
            vertices.push_back(Vec3(x * scale.x + offset.x, 
                                   y * scale.y + offset.y, 
                                   z * scale.z + offset.z));
        }
        else if (prefix == "f") {
            // Face (handles f v1 v2 v3 or f v1/vt1/vn1 format)
            std::string v1str, v2str, v3str;
            iss >> v1str >> v2str >> v3str;
            
            // Parse vertex indices (OBJ indices start at 1)
            auto parseIndex = [](const std::string& s) -> int {
                size_t slashPos = s.find('/');
                std::string indexStr = (slashPos != std::string::npos) ? s.substr(0, slashPos) : s;
                return std::stoi(indexStr) - 1; // Convert to 0-based
            };
            
            int v1 = parseIndex(v1str);
            int v2 = parseIndex(v2str);
            int v3 = parseIndex(v3str);
            
            if (v1 >= 0 && v1 < vertices.size() &&
                v2 >= 0 && v2 < vertices.size() &&
                v3 >= 0 && v3 < vertices.size()) {
                mesh.triangles.push_back(Triangle(vertices[v1], vertices[v2], vertices[v3], color));
            }
        }
    }
    
    file.close();
    std::cout << "Loaded " << mesh.triangles.size() << " triangles from " << filename << "\n";
    return !mesh.triangles.empty();
}

// Global variables for camera control
float cameraYaw = 0.0f;      // Horizontal rotation
float cameraPitch = 0.0f;    // Vertical rotation
Vec3 cameraPos(0, 0, 5);     // Camera position
float cameraSpeed = 0.1f;

bool firstMouse = true;
double lastMouseX = 0.0;
double lastMouseY = 0.0;

// Mouse callback
void mouseCallback(GLFWwindow* window, double xpos, double ypos) {
    if (firstMouse) {
        lastMouseX = xpos;
        lastMouseY = ypos;
        firstMouse = false;
    }
    
    float xoffset = xpos - lastMouseX;
    float yoffset = lastMouseY - ypos; // Reversed since y-coordinates go from bottom to top
    lastMouseX = xpos;
    lastMouseY = ypos;
    
    float sensitivity = 0.002f;
    xoffset *= sensitivity;
    yoffset *= sensitivity;
    
    cameraYaw += xoffset;
    cameraPitch += yoffset;
    
    // Constrain pitch
    if (cameraPitch > 1.5f) cameraPitch = 1.5f;
    if (cameraPitch < -1.5f) cameraPitch = -1.5f;
}

// Keyboard callback
void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (action == GLFW_PRESS || action == GLFW_REPEAT) {
        // Calculate forward and right vectors
        Vec3 forward(
            cosf(cameraPitch) * sinf(cameraYaw),
            sinf(cameraPitch),
            cosf(cameraPitch) * cosf(cameraYaw)
        );
        Vec3 right(
            sinf(cameraYaw - 3.14159f / 2.0f),
            0,
            cosf(cameraYaw - 3.14159f / 2.0f)
        );
        
        switch (key) {
            case GLFW_KEY_ESCAPE:
                glfwSetWindowShouldClose(window, GLFW_TRUE);
                break;
            case GLFW_KEY_W:
                cameraPos = cameraPos + forward * cameraSpeed;
                break;
            case GLFW_KEY_S:
                cameraPos = cameraPos - forward * cameraSpeed;
                break;
            case GLFW_KEY_A:
                cameraPos = cameraPos + right * cameraSpeed;
                break;
            case GLFW_KEY_D:
                cameraPos = cameraPos - right * cameraSpeed;
                break;
            case GLFW_KEY_E:
                cameraPos.y += cameraSpeed;
                break;
            case GLFW_KEY_Q:
                cameraPos.y -= cameraSpeed;
                break;
            case GLFW_KEY_LEFT_CONTROL:
                cameraSpeed = 0.5f; // Sprint
                break;
        }
    }
    
    if (action == GLFW_RELEASE) {
        if (key == GLFW_KEY_LEFT_CONTROL) {
            cameraSpeed = 0.1f; // Normal speed
        }
    }
}

int main(int argc, char** argv) {
    const int width = 1280;
    const int height = 720;
    
    // Initialize GLFW
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return 1;
    }
    
    // Create window
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    
    GLFWwindow* window = glfwCreateWindow(width, height, "CUDA-OpenGL Ray Tracer", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return 1;
    }
    
    glfwMakeContextCurrent(window);
    glfwSetKeyCallback(window, keyCallback);
    glfwSetCursorPosCallback(window, mouseCallback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED); // Capture mouse
    glfwSwapInterval(1);
    
    // Initialize GLEW
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to initialize GLEW\n";
        return 1;
    }
    
    std::cout << "OpenGL Version: " << glGetString(GL_VERSION) << "\n";
    std::cout << "Controls:\n";
    std::cout << "  Mouse: Look around\n";
    std::cout << "  W/A/S/D: Move forward/left/backward/right\n";
    std::cout << "  Space/Shift: Move up/down\n";
    std::cout << "  Ctrl: Sprint\n";
    std::cout << "  ESC: Quit\n\n";
    
    // Create OpenGL texture
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    
    // Create PBO
    GLuint pbo;
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, width * height * 4, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    
    // Register PBO with CUDA
    cudaGraphicsResource* cudaPboResource;
    cudaGraphicsGLRegisterBuffer(&cudaPboResource, pbo, cudaGraphicsMapFlagsWriteDiscard);
    
    // Load OBJ file if provided
    Mesh mesh;
    if (argc > 1) {
        loadOBJ(argv[1], mesh, Vec3(0.8f, 0.3f, 0.3f), Vec3(1, 1, 1), Vec3(0, 0, -3));
    } else {
        std::cout << "No OBJ file provided. Usage: " << argv[0] << " <mesh.obj>\n";
        std::cout << "Loading default scene with spheres...\n\n";
    }
    
    // Create scene
    const int numSpheres = 2;
    Sphere h_spheres[] = {
        Sphere(Vec3(-1.5f, 0, -3), 0.5f, Vec3(0.3f, 1.0f, 0.3f)), // Green sphere
        Sphere(Vec3(0, -100.5f, -3), 100.0f, Vec3(0.8f, 0.8f, 0.8f))  // Ground
    };
    
    // Copy spheres to device
    Sphere* d_spheres;
    cudaMalloc(&d_spheres, numSpheres * sizeof(Sphere));
    cudaMemcpy(d_spheres, h_spheres, numSpheres * sizeof(Sphere), cudaMemcpyHostToDevice);
    
    // Copy triangles to device
    Triangle* d_triangles = nullptr;
    int numTriangles = mesh.triangles.size();
    if (numTriangles > 0) {
        cudaMalloc(&d_triangles, numTriangles * sizeof(Triangle));
        cudaMemcpy(d_triangles, mesh.triangles.data(), numTriangles * sizeof(Triangle), cudaMemcpyHostToDevice);
    }
    
    // Setup kernel dimensions
    dim3 blockSize(16, 16);
    dim3 gridSize(
        (width + blockSize.x - 1) / blockSize.x,
        (height + blockSize.y - 1) / blockSize.y
    );
    
    // Camera setup
    float aspectRatio = float(width) / float(height);
    float viewportHeight = 2.0f;
    float viewportWidth = aspectRatio * viewportHeight;
    float focalLength = 1.0f;
    
    // Shader setup
    const char* vertexShaderSource = R"(
        #version 330 core
        layout (location = 0) in vec2 aPos;
        layout (location = 1) in vec2 aTexCoord;
        out vec2 TexCoord;
        void main() {
            gl_Position = vec4(aPos, 0.0, 1.0);
            TexCoord = aTexCoord;
        }
    )";
    
    const char* fragmentShaderSource = R"(
        #version 330 core
        in vec2 TexCoord;
        out vec4 FragColor;
        uniform sampler2D tex;
        void main() {
            FragColor = texture(tex, TexCoord);
        }
    )";
    
    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertexShader, 1, &vertexShaderSource, nullptr);
    glCompileShader(vertexShader);
    
    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragmentShader, 1, &fragmentShaderSource, nullptr);
    glCompileShader(fragmentShader);
    
    GLuint shaderProgram = glCreateProgram();
    glAttachShader(shaderProgram, vertexShader);
    glAttachShader(shaderProgram, fragmentShader);
    glLinkProgram(shaderProgram);
    
    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);
    
    // Setup quad geometry
    float quadVertices[] = {
        -1.0f,  1.0f,  0.0f, 1.0f,
        -1.0f, -1.0f,  0.0f, 0.0f,
         1.0f, -1.0f,  1.0f, 0.0f,
         1.0f,  1.0f,  1.0f, 1.0f
    };
    unsigned int quadIndices[] = { 0, 1, 2, 0, 2, 3 };
    
    GLuint VAO, VBO, EBO;
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &EBO);
    
    glBindVertexArray(VAO);
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);
    
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(quadIndices), quadIndices, GL_STATIC_DRAW);
    
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);
    
    glBindVertexArray(0);
    
    // Main render loop
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        
        // Calculate camera basis vectors from yaw and pitch
        Vec3 forward(
            cosf(cameraPitch) * sinf(cameraYaw),
            sinf(cameraPitch),
            cosf(cameraPitch) * cosf(cameraYaw)
        );
        forward = forward.normalize();
        
        Vec3 right(
            sinf(cameraYaw - 3.14159f / 2.0f),
            0,
            cosf(cameraYaw - 3.14159f / 2.0f)
        );
        right = right.normalize();
        
        Vec3 up = right.cross(forward);
        
        // Update camera with proper orientation
        Camera camera;
        camera.origin = cameraPos;
        camera.horizontal = right * viewportWidth * -1;
        camera.vertical = up * viewportHeight;
        camera.lowerLeftCorner = camera.origin + forward * focalLength - camera.horizontal * 0.5f - camera.vertical * 0.5f;
        
        // Map PBO
        uchar4* d_output;
        size_t numBytes;
        cudaGraphicsMapResources(1, &cudaPboResource, 0); //Synchronization Point: The function inserts a synchronization barrier between OpenGL and CUDA; This prevents race conditions where OpenGL might still be reading/writing when CUDA tries to access it
        cudaGraphicsResourceGetMappedPointer((void**)&d_output, &numBytes, cudaPboResource); //The driver sets up the virtual address mapping so CUDA can access the physical GPU memory where the PBO lives. This doesn't move data - it just makes the memory visible to CUDA's address space.
        
        // Launch CUDA kernel
        raytraceKernel<<<gridSize, blockSize>>>(d_output, width, height, 
                                                d_spheres, numSpheres,
                                                d_triangles, numTriangles,
                                                camera);
        
        // Unmap PBO
        cudaGraphicsUnmapResources(1, &cudaPboResource, 0);
        
        // Copy from PBO to texture and render
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(shaderProgram);
        glBindTexture(GL_TEXTURE_2D, texture);
        glBindVertexArray(VAO);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);
        
        glfwSwapBuffers(window);
    }
    
    // Cleanup
    cudaGraphicsUnregisterResource(cudaPboResource);
    cudaFree(d_spheres);
    if (d_triangles) cudaFree(d_triangles);
    
    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteBuffers(1, &EBO);
    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &texture);
    glDeleteProgram(shaderProgram);
    
    glfwDestroyWindow(window);
    glfwTerminate();
    
    return 0;
}