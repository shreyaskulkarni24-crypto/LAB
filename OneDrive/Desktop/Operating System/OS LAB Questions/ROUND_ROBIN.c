#include <stdio.h>

int main() {
    int n, q, at[10], bt[10], rem[10], ft[10], tat[10], wt[10], pid[10];
    float awt = 0, atat = 0;
    
    printf("Enter number of processes: ");
    scanf("%d", &n);
    
    printf("Enter time quantum: ");
    scanf("%d", &q);
    
    // Input and initialize
    for(int i = 0; i < n; i++) {
        pid[i] = i + 1;
        printf("Enter Arrival Time and Burst Time for P%d: ", i+1);
        scanf("%d %d", &at[i], &bt[i]);
        rem[i] = bt[i];  // Remaining time = burst time initially
    }
    
    int current_time = 0;
    int completed = 0;
    int queue[100], front = 0, rear = 0;
    int visited[10] = {0};  // Track if process added to queue
    
    // Add first arrived process to queue
    int idx = 0;
    for(int i = 1; i < n; i++) {
        if(at[i] < at[idx]) idx = i;
    }
    queue[rear++] = idx;
    visited[idx] = 1;
    current_time = at[idx];
    
    // Main Round Robin Loop
    while(completed < n) {
        if(front == rear) {
            // Queue empty, find next arrived process
            for(int i = 0; i < n; i++) {
                if(rem[i] > 0 && !visited[i]) {
                    queue[rear++] = i;
                    visited[i] = 1;
                    if(current_time < at[i]) {
                        current_time = at[i];
                    }
                    break;
                }
            }
        }
        
        if(front == rear) break;  // No more processes
        
        int i = queue[front++];  // Dequeue process
        
        // Execute for quantum or remaining time
        if(rem[i] > q) {
            current_time += q;
            rem[i] -= q;
        } else {
            current_time += rem[i];
            ft[i] = current_time;
            tat[i] = ft[i] - at[i];
            wt[i] = tat[i] - bt[i];
            rem[i] = 0;
            completed++;
        }
        
        // Add newly arrived processes to queue
        for(int j = 0; j < n; j++) {
            if(rem[j] > 0 && at[j] <= current_time && !visited[j]) {
                queue[rear++] = j;
                visited[j] = 1;
            }
        }
        
        // Re-add current process if not finished
        if(rem[i] > 0) {
            queue[rear++] = i;
        } else {
            visited[i] = 0;  // Reset for completed process
        }
    }
    
    // Calculate averages
    for(int i = 0; i < n; i++) {
        awt += wt[i];
        atat += tat[i];
    }
    
    // Display
    printf("\nP\tAT\tBT\tFT\tTAT\tWT\n");
    for(int i = 0; i < n; i++) {
        printf("P%d\t%d\t%d\t%d\t%d\t%d\n", 
               pid[i], at[i], bt[i], ft[i], tat[i], wt[i]);
    }
    
    printf("\nAverage Waiting Time: %.2f", awt/n);
    printf("\nAverage Turnaround Time: %.2f\n", atat/n);
    
    return 0;
}
