#include <stdio.h>

int main() {
    int frames, pages, page_faults = 0, page_hits = 0;
    int reference[30], frame[10], last_used[10];
    int i, j, k, flag, lru_index;
    
    printf("Enter number of frames: ");
    scanf("%d", &frames);
    
    printf("Enter number of pages: ");
    scanf("%d", &pages);
    
    printf("Enter reference string: ");
    for(i = 0; i < pages; i++) {
        scanf("%d", &reference[i]);
    }
    
    // Initialize
    for(i = 0; i < frames; i++) {
        frame[i] = -1;
        last_used[i] = -1;
    }
    
    printf("\nPage\tFrames\t\tStatus\n");
    printf("----\t------\t\t------\n");
    
    // Process each page
    for(i = 0; i < pages; i++) {
        flag = 0;
        
        // Check if page in frame
        for(j = 0; j < frames; j++) {
            if(frame[j] == reference[i]) {
                flag = 1;
                last_used[j] = i;  // Update usage time
                page_hits++;
                break;
            }
        }
        
        if(flag == 0) {
            // Page fault - find LRU page
            lru_index = 0;
            for(j = 1; j < frames; j++) {
                if(last_used[j] < last_used[lru_index]) {
                    lru_index = j;
                }
            }
            
            frame[lru_index] = reference[i];
            last_used[lru_index] = i;
            page_faults++;
            
            printf("%d\t", reference[i]);
            for(k = 0; k < frames; k++) {
                if(frame[k] == -1)
                    printf("- ");
                else
                    printf("%d ", frame[k]);
            }
            printf("\t\tPage Fault\n");
        } else {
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
    
    return 0;
}
