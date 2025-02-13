# Makefile to create iPinYou dataset evaluation
BASE=.
ORIGINALFOLDER=./original-data
TRAIN=$(ORIGINALFOLDER)/train
TEST=$(ORIGINALFOLDER)/test

all: init clk train.log test.log advertisers yzx

init: $(ORIGINALFOLDER)
	mkdir ./all

clk: $(TRAIN)
	cat $(TRAIN)/clk*.txt > $(BASE)/all/clk.all.txt

train.log: $(BASE)/schema.txt $(BASE)/all/clk.all.txt
	cat $(TRAIN)/imp*.txt | python3 $(BASE)/python/mkdata.py $+ > $(BASE)/all/train.log.txt
	python3 $(BASE)/python/formalizeua.py $(BASE)/all/train.log.txt

test.log: $(BASE)/schema.txt
	cat $(TEST)/test.txt | python3 $(BASE)/python/mktest.py $+ > $(BASE)/all/test.log.txt
	python3 $(BASE)/python/formalizeua.py $(BASE)/all/test.log.txt

advertisers: $(BASE)/all/train.log.txt $(BASE)/all/test.log.txt
	python3 $(BASE)/python/splitadvertisers.py $(BASE) 25 $(BASE)/all/train.log.txt $(BASE)/all/test.log.txt

yzx: advertisers
	bash $(BASE)/mkyzxdata.sh
