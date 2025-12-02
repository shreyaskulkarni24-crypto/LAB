#include <stdio.h>

int main() {
    int n, at[10], bt[10], ft[10], tat[10], wt[10], pid[10], completed[10] = {0};
    float awt = 0, atat = 0;
    
    printf("Enter number of processes: ");
    scanf("%d", &n);
    
    // Input and assign Process IDs
    for(int i = 0; i < n; i++) {
        pid[i] = i + 1;
        printf("Enter Arrival Time and Burst Time for P%d: ", i+1);
        scanf("%d %d", &at[i], &bt[i]);
    }
    
    int current_time = 0, completed_count = 0;
    
    // SJF Scheduling Logic
    while(completed_count < n) {
        int idx = -1;
        int min_bt = 9999;
        
        // Find process with shortest burst time that has arrived
        for(int i = 0; i < n; i++) {
            if(at[i] <= current_time && completed[i] == 0) {
                if(bt[i] < min_bt) {
                    min_bt = bt[i];
                    idx = i;
                }
                // If burst times equal, choose earlier arrival
                if(bt[i] == min_bt && at[i] < at[idx]) {
                    idx = i;
                }
            }
        }
        
        // If no process ready, advance time
        if(idx == -1) {
            current_time++;
        } else {
            // Execute the shortest job
            current_time += bt[idx];
            ft[idx] = current_time;
            tat[idx] = ft[idx] - at[idx];
            wt[idx] = tat[idx] - bt[idx];
            completed[idx] = 1;
            completed_count++;
        }
    }
    
    // Calculate averages
    for(int i = 0; i < n; i++) {
        awt += wt[i];
        atat += tat[i];
    }
    
    // Display results
    printf("\nP\tAT\tBT\tFT\tTAT\tWT\n");
    for(int i = 0; i < n; i++) {
        printf("P%d\t%d\t%d\t%d\t%d\t%d\n", 
               pid[i], at[i], bt[i], ft[i], tat[i], wt[i]);
    }
    
    printf("\nAverage Waiting Time: %.2f", awt/n);
    printf("\nAverage Turnaround Time: %.2f\n", atat/n);
    
    return 0;
}
