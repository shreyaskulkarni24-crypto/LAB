#include <stdio.h>

int main() {
    int frames, pages, page_faults = 0, page_hits = 0;
    int reference[30], frame[10];
    int i, j, k, flag;
    
    printf("Enter number of frames: ");
    scanf("%d", &frames);
    
    printf("Enter number of pages: ");
    scanf("%d", &pages);
    
    printf("Enter reference string (space-separated): ");
    for(i = 0; i < pages; i++) {
        scanf("%d", &reference[i]);
    }
    
    // Initialize frames to -1 (empty)
    for(i = 0; i < frames; i++) {
        frame[i] = -1;
    }
    
    int replace_index = 0;  // Circular index for FIFO
    
    printf("\nPage\tFrames\t\tStatus\n");
    printf("----\t------\t\t------\n");
    
    // Process each page reference
    for(i = 0; i < pages; i++) {
        flag = 0;
        
        // Check if page already in frame (HIT)
        for(j = 0; j < frames; j++) {
            if(frame[j] == reference[i]) {
                flag = 1;
                page_hits++;
                break;
            }
        }
        
        // Page FAULT
        if(flag == 0) {
            frame[replace_index] = reference[i];
            replace_index = (replace_index + 1) % frames;  // Circular
            page_faults++;
            
            // Display current state
            printf("%d\t", reference[i]);
            for(k = 0; k < frames; k++) {
                if(frame[k] == -1)
                    printf("- ");
                else
                    printf("%d ", frame[k]);
            }
            printf("\t\tPage Fault\n");
        } else {
            // Display HIT
            printf("%d\t", reference[i]);
            for(k = 0; k < frames; k++) {
                if(frame[k] == -1)
                    printf("- ");
                else
                    printf("%d ", frame[k]);
            }
            printf("\t\tHit\n");
        }
    }
    
    printf("\nTotal Page Faults: %d\n", page_faults);
    printf("Total Page Hits: %d\n", page_hits);
    printf("Hit Ratio: %.2f%%\n", (float)page_hits/pages * 100);
    printf("Fault Ratio: %.2f%%\n", (float)page_faults/pages * 100);
    
    return 0;
}
