#include <stdio.h>

int predict(int reference[], int frame[], int frames, int pages, int current_index) {
    int farthest = current_index;
    int replace_index = -1;
    
    for(int i = 0; i < frames; i++) {
        int j;
        for(j = current_index; j < pages; j++) {
            if(frame[i] == reference[j]) {
                if(j > farthest) {
                    farthest = j;
                    replace_index = i;
                }
                break;
            }
        }
        
        // If page never used again, replace it
        if(j == pages) {
            return i;
        }
    }
    
    return (replace_index == -1) ? 0 : replace_index;
}

int main() {
    int frames, pages, page_faults = 0, page_hits = 0;
    int reference[30], frame[10];
    int i, j, k, flag;
    
    printf("Enter number of frames: ");
    scanf("%d", &frames);
    
    printf("Enter number of pages: ");
    scanf("%d", &pages);
    
    printf("Enter reference string: ");
    for(i = 0; i < pages; i++) {
        scanf("%d", &reference[i]);
    }
    
    // Initialize frames
    for(i = 0; i < frames; i++) {
        frame[i] = -1;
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
                page_hits++;
                break;
            }
        }
        
        if(flag == 0) {
            // Page fault - find optimal replacement
            int replace_index = predict(reference, frame, frames, pages, i+1);
            
            frame[replace_index] = reference[i];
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
