#!/bin/bash
#PrimeNumberCheck.sh
read -p "Enter number: " n
flag=1
for((i=2; i*i<=n; i++)); do
    if [ $((n%i)) -eq 0 ]; then
        flag=0
        break
    fi
done
[ $flag -eq 1 ] && echo "Prime" || echo "Not Prime"
