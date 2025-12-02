#include <stdio.h>
#include <pthread.h>
#include <unistd.h>

int rc = 0, data = 0;
pthread_mutex_t m1, m2;

void* reader(void* arg) {
    int id = *((int*)arg);
    
    pthread_mutex_lock(&m1);
    rc++;
    if(rc == 1) pthread_mutex_lock(&m2);
    pthread_mutex_unlock(&m1);
    
    printf("Reader %d: Reading data = %d\n", id, data);
    sleep(1);
    
    pthread_mutex_lock(&m1);
    rc--;
    if(rc == 0) pthread_mutex_unlock(&m2);
    pthread_mutex_unlock(&m1);
    
    return NULL;
}

void* writer(void* arg) {
    int id = *((int*)arg);
    
    pthread_mutex_lock(&m2);
    data++;
    printf("Writer %d: Writing data = %d\n", id, data);
    sleep(1);
    pthread_mutex_unlock(&m2);
    
    return NULL;
}

int main() {
    pthread_t r[3], w[2];
    int rid[3] = {1, 2, 3};
    int wid[2] = {1, 2};
    
    pthread_mutex_init(&m1, NULL);
    pthread_mutex_init(&m2, NULL);
    
    // Hardcoded: 3 readers, 2 writers
    for(int i=0; i<3; i++) 
        pthread_create(&r[i], NULL, reader, &rid[i]);
    for(int i=0; i<2; i++) 
        pthread_create(&w[i], NULL, writer, &wid[i]);
    
    for(int i=0; i<3; i++) 
        pthread_join(r[i], NULL);
    for(int i=0; i<2; i++) 
        pthread_join(w[i], NULL);
    
    pthread_mutex_destroy(&m1);
    pthread_mutex_destroy(&m2);
    
    return 0;
}
