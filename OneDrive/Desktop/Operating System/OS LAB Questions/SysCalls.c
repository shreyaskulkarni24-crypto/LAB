#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <string.h>

int main() {
    printf("=== PROCESS SYSTEM CALLS ===\n");
    
    // fork() - Create child process
    pid_t pid = fork();
    
    if (pid < 0) {
        printf("Fork failed!\n");
        return 1;
    }
    else if (pid == 0) {
        // Child process
        printf("Child: PID=%d, Parent PID=%d\n", getpid(), getppid());
        printf("Child: Executing...\n");
    }
    else {
        // Parent process
        printf("Parent: PID=%d, Child PID=%d\n", getpid(), pid);
        wait(NULL);  // Wait for child
        printf("Parent: Child completed\n");
    }
    
    printf("\n=== FILE SYSTEM CALLS ===\n");
    
    // open() - Create/open file
    int fd = open("test.txt", O_CREAT | O_RDWR, 0644);
    if (fd < 0) {
        printf("File open failed!\n");
        return 1;
    }
    printf("File opened: FD=%d\n", fd);
    
    // write() - Write to file
    char data[] = "Hello OS Lab!";
    int bytes = write(fd, data, strlen(data));
    printf("Wrote %d bytes\n", bytes);
    
    // lseek() - Move to beginning
    lseek(fd, 0, SEEK_SET);
    
    // read() - Read from file
    char buffer[50];
    int read_bytes = read(fd, buffer, sizeof(buffer));
    buffer[read_bytes] = '\0';
    printf("Read %d bytes: %s\n", read_bytes, buffer);
    
    // close() - Close file
    close(fd);
    printf("File closed\n");
    
    return 0;
}
