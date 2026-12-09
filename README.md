python -c "open('carrier.bin','wb').write(b'\x7f\x00'*1000000)"
"C:\Users\User\radioconda\Library\bin\hackrf_transfer.exe" -t carrier.bin -f 1400200000 -s 2000000 -x 35 -a 1 -R
