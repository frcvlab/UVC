#
# Logging class for UCIC experiments
# dml F21
# Supports
# 1. textoutput file for logs for debug
# 2. CSV output file for detailed scores
# 3. CSV output of final score averages
#
# UCIC Log File class
#
import datetime as dt
#
#
numberOfMethods=8 #number of methods being tested/scored and reported
#
#
class UCIClog:
    def __init__(self,idstring): #opens the file
        self.froot = "UCICrun"+idstring+str(dt.datetime.now()).replace(' ','-',1)
        
        self.fname = self.froot+".txt"
        self.log = open(self.fname,"w")
        
        self.fname = self.froot+".csv"
        self.csv = open(self.fname,"w")
        
        self.fname = self.froot+"Summary"+".csv"
        self.summarycsv = open(self.fname,"w")
        self.summaryHeader()
        
        self.idstring=idstring
        print("UCIClog: opened logfiles with rootname ",self.froot)
        self.resetScores()
        return
        
    def logHeader(self,methods2test,cycles,idtext):
        if len(methods2test)>numberOfMethods:
            print("**ERROR: unsupported number of methods being tested\n")
            exit()
        self.log.write("UCIC Logfile rootname "+self.froot+"\n")
        self.log.write("Lookaround methods tested: "+str(methods2test)+"\n")
        self.log.write("Number of cycles of testing: "+str(cycles)+"\n")
        self.log.write("Experiment ID text: "+idtext+"\n")
        self.log.write("___End of header text______\n")
        return
        
    def summaryHeader(self): # a lot hardwired in this function, be careful
        methodNames=["SIFTWI","YOLO1","SIFTLR","SIFTTB","SIFTLMR","SIFTTMB","YOLO2","YOLO3"]
        columnNames=["-M1Score","-MgScore","-MgMax","-M1#LM","-Mg#LM","-Sep"]
        numMethods=len(methodNames)
        numColumns=len(columnNames)
        for i in range(numMethods):
            for j in range(numColumns):
                self.summarycsv.write(methodNames[i]+columnNames[j]+",")
            self.summarycsv.write(",")
        self.summarycsv.write("\n")
        return
       
       
    def logString(self,logstring):
        self.log.write(logstring+"\n")
        return
        
    def csvString(self,logstring):
        self.csv.write(logstring+"\n")
        return
        
    # reset all the score lists back to empty
    def resetScores(self):
        self.scoreLists = [0]*numberOfMethods
        self.scoreNT = [0]*numberOfMethods
        self.scoreSP = [0]*numberOfMethods
        for i in range(numberOfMethods):
            self.scoreLists[i] = [ [], [], [] ]
            self.scoreSP[i]=[] # spacings between robot positions
            self.scoreNT[i]=[ [], [] ] # targets with and without subimages
        return
    
    # add non zero scores to the score list for method
    def updateScores(self,method,s1,s2,s3,sp=0,nt1=0,nt2=0):
        if method>numberOfMethods:
            print("UCICLog: Error updateScores, method too big ",method)
            exit()
        if s1>0: # only add non-zero scores
            self.scoreLists[method][0].append(s1)
        if s2>0:
            self.scoreLists[method][1].append(s2)
        if s3>0:
            self.scoreLists[method][2].append(s3)
        if sp>0:
            self.scoreSP[method].append(sp)
        if nt1>0:
            self.scoreNT[method][0].append(nt1)
        if nt2>0:
            self.scoreNT[method][1].append(nt2)
             
        print("UCICLog: Scores updated\n");
        return
    
    # Write a summary line with the average of all scores so far
    def writeScoreSummary(self):
        CMA=","
        for m in range(numberOfMethods):
            av1 = round(sum(self.scoreLists[m][0])/max(1,len(self.scoreLists[m][0])),2)
            av2 = round(sum(self.scoreLists[m][1])/max(1,len(self.scoreLists[m][1])),2)
            av3 = round(sum(self.scoreLists[m][2])/max(1,len(self.scoreLists[m][2])),2)
            
            av4a = round(sum(self.scoreNT[m][0])/max(1,len(self.scoreNT[m][0])),2)            
            av4b = round(sum(self.scoreNT[m][1])/max(1,len(self.scoreNT[m][1])),2)
            av5 = round(sum(self.scoreSP[m])/max(1,len(self.scoreSP[m])),2)
            self.summarycsv.write(str(av1)+CMA+str(av2)+CMA+str(av3)+CMA+str(av4a)+CMA+str(av4b)+CMA+str(av5)+CMA+CMA)
        self.summarycsv.write("\n")
        return
     
        
    def close(self):
        self.log.write(str(dt.datetime.now())+"\n")
        self.log.write("***************** end of log **************"+"\n")
        self.log.close()
        self.csv.close()
        self.summarycsv.close()
        return
