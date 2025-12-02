#include <stdio.h>

int main() {
    int n, at[10], bt[10], ft[10], tat[10], wt[10], pid[10];
    float awt = 0, atat = 0;
    
    printf("Enter number of processes: ");
    scanf("%d", &n);
    
    // Input and assign Process IDs
    for(int i = 0; i < n; i++) {
        pid[i] = i + 1;  // Store original process number
        printf("Enter Arrival Time and Burst Time for P%d: ", i+1);
        scanf("%d %d", &at[i], &bt[i]);
    }
    
    // Sort by Arrival Time (Bubble Sort)
    for(int i = 0; i < n-1; i++) {
        for(int j = 0; j < n-i-1; j++) {
            if(at[j] > at[j+1]) {
                // Swap AT
                int temp = at[j];
                at[j] = at[j+1];
                at[j+1] = temp;
                
                // Swap BT
                temp = bt[j];
                bt[j] = bt[j+1];
                bt[j+1] = temp;
                
                // Swap PID 
                temp = pid[j];
                pid[j] = pid[j+1];
                pid[j+1] = temp;
            }
        }
    }
    
    // Calculate Finish Time
    int current_time = 0;
    for(int i = 0; i < n; i++) {
        if(current_time < at[i]) {
            current_time = at[i];
        }
        current_time += bt[i];
        ft[i] = current_time;
    }
    
    // Calculate TAT and WT
    for(int i = 0; i < n; i++) {
        tat[i] = ft[i] - at[i];
        wt[i] = tat[i] - bt[i];
        awt += wt[i];
        atat += tat[i];
    }
    
    // Display with correct Process IDs
    printf("\nP\tAT\tBT\tFT\tTAT\tWT\n");
    for(int i = 0; i < n; i++) {
        printf("P%d\t%d\t%d\t%d\t%d\t%d\n", 
               pid[i], at[i], bt[i], ft[i], tat[i], wt[i]);
    }
    
    printf("\nAverage Waiting Time: %.2f", awt/n);
    printf("\nAverage Turnaround Time: %.2f\n", atat/n);
    
    return 0;
}
