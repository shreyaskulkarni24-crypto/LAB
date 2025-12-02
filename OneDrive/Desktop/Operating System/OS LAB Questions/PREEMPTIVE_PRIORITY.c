#include <stdio.h>

int main() {
    int n, at[10], bt[10], pr[10], rem[10], ft[10], tat[10], wt[10], pid[10];
    float awt = 0, atat = 0;
    
    printf("Enter number of processes: ");
    scanf("%d", &n);
    
    // Input
    for(int i = 0; i < n; i++) {
        pid[i] = i + 1;
        printf("Enter AT, BT, Priority for P%d (lower number = higher priority): ", i+1);
        scanf("%d %d %d", &at[i], &bt[i], &pr[i]);
        rem[i] = bt[i];  // Remaining time
    }
    
    int current_time = 0, completed = 0;
    int last_process = -1;
    
    printf("\nGantt Chart Timeline:\n");
    
    // Preemptive Priority Scheduling
    while(completed < n) {
        int idx = -1;
        int highest_priority = 9999;
        
        // Find highest priority process at current time
        for(int i = 0; i < n; i++) {
            if(at[i] <= current_time && rem[i] > 0) {
                if(pr[i] < highest_priority) {
                    highest_priority = pr[i];
                    idx = i;
                }
                // Tie-breaker: Earlier arrival
                if(pr[i] == highest_priority && at[i] < at[idx]) {
                    idx = i;
                }
            }
        }
        
        if(idx == -1) {
            // No process ready, CPU idle
            current_time++;
        } else {
            // Execute for 1 time unit
            if(last_process != idx) {
                if(last_process != -1) printf(" | ");
                printf("P%d(%d-%d)", pid[idx], current_time, current_time+1);
                last_process = idx;
            }
            
            rem[idx]--;
            current_time++;
            
            // Process completed
            if(rem[idx] == 0) {
                ft[idx] = current_time;
                tat[idx] = ft[idx] - at[idx];
                wt[idx] = tat[idx] - bt[idx];
                completed++;
            }
        }
    }
    
    printf("\n\n");
    
    // Calculate averages
    for(int i = 0; i < n; i++) {
        awt += wt[i];
        atat += tat[i];
    }
    
    // Display
    printf("P\tAT\tBT\tPR\tFT\tTAT\tWT\n");
    for(int i = 0; i < n; i++) {
        printf("P%d\t%d\t%d\t%d\t%d\t%d\t%d\n", 
               pid[i], at[i], bt[i], pr[i], ft[i], tat[i], wt[i]);
    }
    
    printf("\nAverage Waiting Time: %.2f", awt/n);
    printf("\nAverage Turnaround Time: %.2f\n", atat/n);
    
    return 0;
}
