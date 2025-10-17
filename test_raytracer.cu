// Standard library includes FIRST
#include <iostream>
#include <cmath>

// CRITICAL: Include order matters!
// GLEW must be included BEFORE any OpenGL headers (including cuda_gl_interop.h and GLFW)
#include <GL/glew.h>

// Now safe to include CUDA GL interop
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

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
    
    __host__ __device__ float length() const {
        return sqrtf(x * x + y * y + z * z);
    }
    
    __host__ __device__ Vec3 normalize() const {
        float len = length();
        return Vec3(x / len, y / len, z / len);
    }
};

// Simple ray structure
struct Ray {
    Vec3 origin;
    Vec3 direction;
    
    __device__ Ray(const Vec3& o, const Vec3& d) 
        : origin(o), direction(d) {}
    
    __device__ Vec3 at(float t) const {
        return origin + direction * t;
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

// Main ray tracing kernel - writes directly to OpenGL texture
__global__ void raytraceKernel(uchar4* outputBuffer, int width, int height,
                               Sphere* spheres, int numSpheres, Camera camera) {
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
    Vec3 color(0.5f, 0.7f, 1.0f); 
    float closestT = 1e30f;
    int hitSphere = -1;
    Vec3 hitNormal;
    
    // Find closest intersection
    for (int i = 0; i < numSpheres; i++) {
        float t;
        Vec3 normal;
        if (intersectSphere(ray, spheres[i], 0.001f, closestT, t, normal)) {
            closestT = t;
            hitSphere = i;
            hitNormal = normal;
        }
    }
    
    // Shade the hit point
    if (hitSphere >= 0) {
        // Simple diffuse shading
        Vec3 lightDir = Vec3(1, 1, 1).normalize();
        float diffuse = fmaxf(0.0f, hitNormal.dot(lightDir));
        
        Vec3 sphereColor = spheres[hitSphere].color;
        color = sphereColor * (0.3f + 0.7f * diffuse); // ambient + diffuse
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

// Global variables for camera control
float cameraAngle = 0.0f;
float cameraRadius = 0.0f;
float cameraHeight = 0.0f;

// Keyboard callback
void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (action == GLFW_PRESS || action == GLFW_REPEAT) {
        switch (key) {
            case GLFW_KEY_ESCAPE:
                glfwSetWindowShouldClose(window, GLFW_TRUE);
                break;
            case GLFW_KEY_LEFT:
                cameraAngle -= 0.1f;
                break;
            case GLFW_KEY_RIGHT:
                cameraAngle += 0.1f;
                break;
            case GLFW_KEY_W:
                cameraRadius += 0.1f;
                break;
            case GLFW_KEY_S:
                cameraRadius -= 0.1f;
                break;
            case GLFW_KEY_UP:
                cameraHeight += 0.1f;
                break;
            case GLFW_KEY_DOWN:
                cameraHeight -= 0.1f;
                break;
        }
    }
}

int main() {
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
    glfwSwapInterval(1); // Enable vsync
    
    // Initialize GLEW
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        std::cerr << "Failed to initialize GLEW\n";
        return 1;
    }
    
    std::cout << "OpenGL Version: " << glGetString(GL_VERSION) << "\n";
    std::cout << "Controls:\n";
    std::cout << "  Left/Right Arrow: Rotate camera\n";
    std::cout << "  Up/Down Arrow: Move camera vertically\n";
    std::cout << "  W/S: Move camera forward/backward\n";
    std::cout << "  ESC: Quit\n\n";
    
    // Create OpenGL texture
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    
    // Create PBO (Pixel Buffer Object) for CUDA-OpenGL interop
    GLuint pbo;
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, width * height * 4, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    
    // Register PBO with CUDA
    cudaGraphicsResource* cudaPboResource;
    cudaGraphicsGLRegisterBuffer(&cudaPboResource, pbo, cudaGraphicsMapFlagsWriteDiscard);
    
    // Create scene on host
    const int numSpheres = 4;
    Sphere h_spheres[] = {
        Sphere(Vec3(0, 0, -3), 0.5f, Vec3(1.0f, 0.3f, 0.3f)),      // Red sphere
        Sphere(Vec3(-1, -0.3f, -2.5f), 0.3f, Vec3(0.3f, 1.0f, 0.3f)), // Green sphere
        Sphere(Vec3(0.8f, -0.2f, -2), 0.3f, Vec3(0.3f, 0.3f, 1.0f)),  // Blue sphere
        Sphere(Vec3(0, -100.5f, -3), 100.0f, Vec3(0.8f, 0.8f, 0.8f))  // Ground plane
    };
    
    // Copy spheres to device
    Sphere* d_spheres;
    cudaMalloc(&d_spheres, numSpheres * sizeof(Sphere));
    cudaMemcpy(d_spheres, h_spheres, numSpheres * sizeof(Sphere), cudaMemcpyHostToDevice);
    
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
    
    // Simple quad vertex data for rendering the texture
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
    
    // Compile shaders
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
        // positions   // texCoords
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
        
        // Update camera
        Camera camera;
        camera.origin = Vec3(
            sinf(cameraAngle) * cameraRadius,
            cameraHeight,
            cosf(cameraAngle) * cameraRadius
        );
        
        Vec3 horizontal(viewportWidth, 0, 0);
        Vec3 vertical(0, viewportHeight, 0);
        camera.horizontal = horizontal;
        camera.vertical = vertical;
        camera.lowerLeftCorner = camera.origin - horizontal * 0.5f - 
                                  vertical * 0.5f - Vec3(0, 0, focalLength);
        
        // Map PBO to get CUDA pointer
        uchar4* d_output;
        size_t numBytes;
        cudaGraphicsMapResources(1, &cudaPboResource, 0);
        cudaGraphicsResourceGetMappedPointer((void**)&d_output, &numBytes, cudaPboResource);
        
        // Launch CUDA kernel - renders directly to mapped PBO
        raytraceKernel<<<gridSize, blockSize>>>(d_output, width, height, d_spheres, numSpheres, camera);
        
        // Unmap PBO
        cudaGraphicsUnmapResources(1, &cudaPboResource, 0);
        
        // Copy from PBO to texture
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        
        // Render quad with texture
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