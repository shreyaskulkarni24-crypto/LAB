#include <stdio.h>
#include <stdbool.h>

int main() {
    int n, m, i, j, k;
    
    printf("Enter number of processes: ");
    scanf("%d", &n);
    
    printf("Enter number of resource types: ");
    scanf("%d", &m);
    
    int allocation[10][10], max[10][10], need[10][10];
    int available[10], work[10], finish[10], safe_sequence[10];
    
    // Input Allocation Matrix
    printf("\nEnter Allocation Matrix (%dx%d):\n", n, m);
    for(i = 0; i < n; i++) {
        printf("Process P%d: ", i);
        for(j = 0; j < m; j++) {
            scanf("%d", &allocation[i][j]);
        }
    }
    
    // Input Max Matrix
    printf("\nEnter Max Matrix (%dx%d):\n", n, m);
    for(i = 0; i < n; i++) {
        printf("Process P%d: ", i);
        for(j = 0; j < m; j++) {
            scanf("%d", &max[i][j]);
        }
    }
    
    // Input Available Resources
    printf("\nEnter Available Resources (%d values): ", m);
    for(j = 0; j < m; j++) {
        scanf("%d", &available[j]);
    }
    
    // Calculate Need Matrix
    printf("\n--- NEED MATRIX ---\n");
    for(i = 0; i < n; i++) {
        for(j = 0; j < m; j++) {
            need[i][j] = max[i][j] - allocation[i][j];
            printf("%d ", need[i][j]);
        }
        printf("\n");
    }
    
    // Initialize Work and Finish
    for(j = 0; j < m; j++) {
        work[j] = available[j];
    }
    for(i = 0; i < n; i++) {
        finish[i] = 0;  // false
    }
    
    // Safety Algorithm
    printf("\n--- SAFETY ALGORITHM EXECUTION ---\n");
    int count = 0;
    
    while(count < n) {
        bool found = false;
        
        for(i = 0; i < n; i++) {
            if(finish[i] == 0) {  // Process not finished
                
                // Check if Need[i] <= Work
                bool can_allocate = true;
                for(j = 0; j < m; j++) {
                    if(need[i][j] > work[j]) {
                        can_allocate = false;
                        break;
                    }
                }
                
                if(can_allocate) {
                    // Allocate resources
                    printf("Process P%d: ", i);
                    printf("Need=");
                    for(j = 0; j < m; j++) {
                        printf("%d ", need[i][j]);
                    }
                    printf("< Work=");
                    for(j = 0; j < m; j++) {
                        printf("%d ", work[j]);
                    }
                    printf("✓\n");
                    
                    // Release resources (add Allocation to Work)
                    for(j = 0; j < m; j++) {
                        work[j] += allocation[i][j];
                    }
                    
                    printf("  → P%d finishes. New Work=", i);
                    for(j = 0; j < m; j++) {
                        printf("%d ", work[j]);
                    }
                    printf("\n\n");
                    
                    safe_sequence[count++] = i;
                    finish[i] = 1;
                    found = true;
                }
            }
        }
        
        if(!found) {
            printf("System is in UNSAFE state! Deadlock possible.\n");
            return 0;
        }
    }
    
    // All processes finished
    printf("--- RESULT ---\n");
    printf("System is in SAFE state!\n");
    printf("Safe Sequence: ");
    for(i = 0; i < n; i++) {
        printf("P%d ", safe_sequence[i]);
        if(i < n-1) printf("→ ");
    }
    printf("\n");
    
    return 0;
}
