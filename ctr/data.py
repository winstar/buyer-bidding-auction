"""
This script provides functions for:
    1. Setting up a random seed for reproducibility.
    2. Converting time into fractions.
    3. Converting data into the libsvm format.
    4. Converting original log data into csv format.
"""
import csv
import operator
import argparse
import random
import numpy as np
import os

def setup_seed(seed):
    """
    Sets up the random seed for numpy and random libraries.

    Args:
        seed (int): The seed value.
    """
    np.random.seed(seed)
    random.seed(seed)

def to_time_frac(hour, min, time_frac_dict):
    """
    Converts the given hour and minute into a time fraction based on the provided dictionary.

    Args:
        hour (int): The hour.
        min (int): The minute.
        time_frac_dict (dict): A dictionary mapping hours to minute ranges and their corresponding fraction indices.

    Returns:
        str: The time fraction index as a string.
    """
    for key in time_frac_dict[hour].keys():
        if key[0] <= min <= key[1]:
            return str(time_frac_dict[hour][key])

def to_libsvm_encode(datapath, time_frac_dict):
    """
    Converts the bid data in the specified directory to the libsvm format.

    This function reads the 'train.bid.csv' and 'test.bid.csv' files,
    performs feature engineering and encoding, and writes the data in libsvm format to
    'train.bid.txt' and 'test.bid.txt' respectively. It also creates a 'feat.bid.txt' file
    containing the feature index mapping.

    Args:
        datapath (str): The path to the directory containing the data files.
        time_frac_dict (dict): A dictionary for time fraction conversion.
    """
    print('Converting to libsvm encoding')
    oses = ["windows", "ios", "mac", "android", "linux"]
    browsers = ["chrome", "sogou", "maxthon", "safari", "firefox", "theworld", "opera", "ie"]

    f1s = ["weekday", "hour", "IP", "region", "city", "adexchange", "domain", "slotid", "slotwidth", "slotheight",
           "slotvisibility", "slotformat", "creative", "advertiser"]

    f1sp = ["useragent", "slotprice"]

    def feat_trans(name, content):
        """
        Transforms features based on their name and content.

        Args:
            name (str): The name of the feature.
            content (str): The content of the feature.

        Returns:
            str: The transformed feature.
        """
        # Feature transformation
        content = content.lower()
        # Operating system and browser
        if name == "useragent":
            operation = "other"
            for o in oses:
                if o in content:
                    operation = o
                    break
            browser = "other"
            for b in browsers:
                if b in content:
                    browser = b
                    break
            return operation + "_" + browser
        # Floor price
        if name == "slotprice":
            price = int(content)
            if price > 100:
                return "101+"
            elif price > 50:
                return "51-100"
            elif price > 10:
                return "11-50"
            elif price > 0:
                return "1-10"
            else:
                return "0"

    def getTags(content):
        """
        Extracts and returns a list of usertags from the given content.

        Args:
            content: usertag content string

        Returns:
            A list of usertags
        """
        if content == '\n' or len(content) == 0:
            return ["null"]
        return content.strip().split(',')[:5]

    # initialize
    namecol = {}  # Dictionary of name columns
    featindex = {}  # Feature index dictionary
    maxindex = 0  # Maximum index

    fi = open(os.path.join(datapath, 'train.bid.csv'), 'r')

    first = True

    featindex['truncate'] = maxindex  # Add a truncate feature
    maxindex += 1

    for line in fi:
        s = line.split(',')
        # Initialize name column dictionary and feature encoding
        if first:
            first = False
            for i in range(0, len(s)):
                namecol[s[i].strip()] = i
                if i > 0:
                    featindex[str(i) + ':other'] = maxindex  # Add an "other" category for each feature
                    maxindex += 1
            continue
        # First group of features
        for f in f1s:
            col = namecol[f]
            content = s[col]
            feat = str(col) + ':' + content
            if feat not in featindex:
                featindex[feat] = maxindex
                maxindex += 1
        # Second group of features (needs transformation)
        for f in f1sp:
            col = namecol[f]
            content = feat_trans(f, s[col])
            feat = str(col) + ':' + content
            if feat not in featindex:
                featindex[feat] = maxindex
                maxindex += 1

        # usertag tag trick
        col = namecol["usertag"]
        tags = getTags(s[col])
        # for tag in tags:
        feat = str(col) + ':' + ''.join(tags)
        if feat not in featindex:
            featindex[feat] = maxindex
            maxindex += 1

    print('feature size: ' + str(maxindex))
    # Feature index sorting
    featvalue = sorted(featindex.items(), key=operator.itemgetter(1))

    # Write feature index table
    fo = open(os.path.join(datapath, 'feat.bid.txt'), 'w')
    fo.write(str(maxindex) + '\n')
    for fv in featvalue:
        fo.write(fv[0] + '\t' + str(fv[1]) + '\n')
    fo.close()

    # indexing train
    print('indexing ' + datapath + '/train.bid.csv')
    fi = open(os.path.join(datapath, 'train.bid.csv'), 'r')
    fo = open(os.path.join(datapath, 'train.bid.txt'), 'w')

    first = True
    for line in fi:
        if first:
            first = False
            continue
        s = line.split(',')
        time_frac = s[4][8: 12]
        # click + winning price + hour + time_frac
        fo.write(s[0] + ',' + s[23] + ',' + s[2] + ',' + to_time_frac(int(time_frac[0:2]), int(time_frac[2:4]),
                                                                      time_frac_dict) + ',' + str(s[4]))
        index = featindex['truncate']
        fo.write(',' + str(index))
        for f in f1s:  # every direct first order feature
            col = namecol[f]
            content = s[col]
            feat = str(col) + ':' + content
            if feat not in featindex:
                feat = str(col) + ':other'
            index = featindex[feat]
            fo.write(',' + str(index))

        for f in f1sp:
            col = namecol[f]
            content = feat_trans(f, s[col])
            feat = str(col) + ':' + content
            if feat not in featindex:
                feat = str(col) + ':other'
            index = featindex[feat]
            fo.write(',' + str(index))

        # usertag tag trick
        col = namecol["usertag"]
        tags = getTags(s[col])
        # for tag in tags:
        feat = str(col) + ':' + ''.join(tags)
        if feat not in featindex:
            feat = str(col) + ':other'
        index = featindex[feat]
        fo.write(',' + str(index))
        fo.write('\n')
    fo.close()

    # indexing test
    print('indexing ' + datapath + '/test.bid.csv')
    fi = open(os.path.join(datapath, 'test.bid.csv'), 'r')
    fo = open(os.path.join(datapath, 'test.bid.txt'), 'w')

    first = True
    for line in fi:
        if first:
            first = False
            continue
        s = line.split(',')
        time_frac = s[4][8: 12]
        fo.write(s[0] + ',' + s[23] + ',' + s[2] + ',' + to_time_frac(int(time_frac[0:2]), int(time_frac[2:4]),
                                                                      time_frac_dict) + ',' + str(s[4]))
        index = featindex['truncate']
        fo.write(',' + str(index))
        for f in f1s:  # every direct first order feature
            col = namecol[f]
            if col >= len(s):
                print('col: ' + str(col))
                print(line)
            content = s[col]
            feat = str(col) + ':' + content
            if feat not in featindex:
                feat = str(col) + ':other'
            index = featindex[feat]
            fo.write(',' + str(index))
        for f in f1sp:
            col = namecol[f]
            content = feat_trans(f, s[col])
            feat = str(col) + ':' + content
            if feat not in featindex:
                feat = str(col) + ':other'
            index = featindex[feat]
            fo.write(',' + str(index))
        col = namecol["usertag"]
        tags = getTags(s[col])
        # for tag in tags:
        feat = str(col) + ':' + ''.join(tags)
        if feat not in featindex:
            feat = str(col) + ':other'
        index = featindex[feat]
        fo.write(',' + str(index))
        fo.write('\n')
    fo.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='../data/')
    parser.add_argument('--dataset_type', default='train/', help='train or test')
    parser.add_argument('--campaign_id', default='1458/', help='e.g. 1458')
    parser.add_argument('--is_to_csv', default=True)

    setup_seed(1)

    args = parser.parse_args()
    print("Dataset：" + args.campaign_id)
    data_path = os.path.join(args.data_path, args.dataset_type, args.campaign_id)

    # Time is divided into 96 segments, one every 15 minutes
    time_frac_dict = {}  # Time segment dictionary
    count = 0  # counter
    for i in range(24):
        hour_frac_dict = {}  # Hour segment dictionary
        for item in [(0, 15), (15, 30), (30, 45), (45, 60)]:
            hour_frac_dict.setdefault(item, count)  # set default value
            count += 1
        time_frac_dict.setdefault(i, hour_frac_dict)  # set default value

    # Convert to csv
    if args.is_to_csv:
        print('Converting to csv')

        with open(os.path.join(data_path, 'train.bid.csv'), 'w', newline='') as csv_file:  # newline prevents a blank line every two lines
            spam_writer = csv.writer(csv_file, dialect='excel')  # Read the txt file to be converted, the words in each line of the file are separated by @@@ characters
            with open(os.path.join(data_path, 'train.log.txt'), 'r') as filein:
                for i, line in enumerate(filein):
                    line_list = line.strip('\n').split('\t')
                    spam_writer.writerow(line_list)
        print('train-data read and write completed')

        with open(os.path.join(data_path, 'test.bid.csv'), 'w', newline='') as csv_file:  # newline prevents a blank line every two lines
            spam_writer = csv.writer(csv_file, dialect='excel')  # Read the txt file to be converted, the words in each line of the file are separated by @@@ characters
            with open(os.path.join(data_path, 'test.log.txt'), 'r') as filein:
                for i, line in enumerate(filein):
                    line_list = line.strip('\n').split('\t')
                    spam_writer.writerow(line_list)
        print('test-data read and write completed')

    to_libsvm_encode(data_path, time_frac_dict)
    os.remove(os.path.join(data_path, 'train.bid.csv'))
    os.remove(os.path.join(data_path, 'test.bid.csv'))
