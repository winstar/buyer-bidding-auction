advertisers="1458 3386 3476 3358 3427"

for advertiser in $advertisers; do
    echo $advertiser
    python python/mkyzx.py $advertiser/train.log.txt $advertiser/test.log.txt $advertiser/train.yzx.txt $advertiser/test.yzx.txt $advertiser/featindex.txt
done

