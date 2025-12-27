#
#
# was: BC scenario test class
#
# WAVN class. provides basic WAVN functionality
#for a team of robots.
#
# dml Mar 202
#
# modified to save intermediate results during search
#
import sys
import copy
#
import M_ALV2 as malv # robot functionality
#
import UCIClog as lg # logging
import math
import random
random.seed()
import datetime as dt
import time as tm # for metrics

import cv2 # for reading images

import wavnbfs as treesearch

# preloaded WAVN camera views for WAVN4 work
# path name
WAVN_PRELOAD = "/home/labaccount/ROS/Homing/WAVNviews"

WAVN_MISSIONLOG ="missionlog.csv"
WAVN_TRACKLOG = "tracklog.csv"
WAVN_METRICS = "metrics.csv"
CMA=","
              
# wide area navigation class
#

# a global vriable to allow inside access to wavn team members
# this allows the blockchain findcommonlandmark to 'know about' the
# other robots in the team

gWavn = None

class WAVN():

    
    def __init__(self,numRobots=2,modelName='T',initP=[],simFlag=True,useMethod=1,bcFlag=False,logFlag=False):
        global gWavn 
        self.numRobots=numRobots # size of the team
        self.modelName=modelName
        self.simFlag=simFlag
        self.bcFlag=bcFlag
        self.initP=initP
        self.team=[None]*numRobots # team of robots
        self.ateam=[None]*numRobots # active team of robots
        self.name=[None]*numRobots # their names
        self.teamByName = {} # dictionary of teams indexed by name
        self.initial=[None]*numRobots # initial position for each team member
        malv.rospy.init_node('WAVN_ALV_node', anonymous=False)
        self.makeTeam()
        self.ateam=self.team # default full team is active
        # team now made
        #self.log = lg.UCIClog('WAVN')
        self.clMethod=useMethod #1 # common landmark detection method 0=SIFT, 1=YOLO/SIFT
        methodStr="WAVN: useMethod="+str(useMethod)+" 0=SIFT, 1=YOLO/SIFT"
        print(methodStr)
        #search variables
        self.goalDest=None # set the goal for a wavn search
        self.goalDestT=0   # set the threshold for a goal image
        #self.gmodels=wavn.readModels("../Homing/navigationedit_coords.csv")
        self.displayName="WAVN Display"
        # logs
        self.datestring = str(dt.datetime.now()).replace(' ','-').replace(':','-')
        self.missionlog,self.tracklog,self.metriclog=None,None,None
        self.logFlag=logFlag # is loggin enabled?
        if not self.logFlag:
            print("WAVN: Logging is disabled. No log files will be created.")
        self.initMissionLog()
        self.logMission(methodStr)
        self.initTrackLog()
        self.visualdebug=False
        #metrics
        self.fcl_time=[]
        self.findpath_time=[]
        self.update_time=[]
        self.user_metrics=[]
        self.findPathCtr=0 # number of paths generated
        self.initCLCache()
        gWavn=self
        print("WAVN: init complete.")
        return
    
    # make a list of ALVbot instances for this class
    def makeTeam(self):
        #
        print("WAVN: Init - making robot team of size {} using class {}".format(self.numRobots,self.modelName))
        for r in range(self.numRobots):
            name = self.modelName+str(r+1) # e.g., T1 or P1
            self.team[r] = malv.ALVbot(name,simFlag=self.simFlag,bcFlag=self.bcFlag)
            self.name[r] = name
            self.team[r].setVel(0,0)
            self.team[r].yolo.thresh=0.25
            self.teamByName[name]=self.team[r]
            if len(self.initP)==self.numRobots: # initial positions specified
                P=self.initP[r]
                self.initial[r]=P
                if self.simFlag:
                    self.team[r].teleport(P[0],P[1],P[2] )
        return
        
    # replace the ALVBot instances in this class
    def resetTeam(self):
        for r in range(self.numRobots):
            del self.team[r]
        self.makeTeam()
        return
    # sets the active team to a 0-based consecutive sublist of the team
    # ie [0,1] [0,1,2] etc
    def setATeam(self,tList):  
        self.ateam=[]
        for i in tList:
            self.ateam.append( self.team[i] )
        
    #
    # Logging Functions for WAVN
    #
    def initMissionLog(self):
        if not self.logFlag:
            return
        fname = "wavn"+self.datestring+WAVN_MISSIONLOG
        self.missionlog = open(fname,"w")
        fname = "wavn"+self.datestring+WAVN_METRICS
        self.metriclog = open(fname,"w")
        return
        
    def logMission(self,str):
        if not self.logFlag:
            return
        self.missionlog.write(str+"\n")
        return
        
    #tracklogs modified to include robotposition
    
    def initTrackLog(self):
        if not self.logFlag:
            return
        fname = "wavn"+self.datestring+WAVN_TRACKLOG
        self.tracklog = open(fname,"w")
        self.trackid=0
        CMA=","
        writeList=["robot",CMA,"x",CMA,"y",CMA,"t",CMA,"tid","\n"]
        for s in writeList:
            self.tracklog.write(str(s))
        return
        
    #add record for one point in track. Assumes if is first item    
    def logTrackPoint3(self,rid,x,y):
        if not self.logFlag:
            return
        CMA=","
        #print(rid,x,y)
        writeList=[rid,CMA,round(x,2),CMA,round(y,2),CMA,tm.time(),CMA,self.trackid,"\n"]
        for s in writeList:
            self.tracklog.write(str(s))
        return
        
    def logTrackPoint4(self,rid,x,y,t):
        if not self.logFlag:
            return
        CMA=","
        #print(rid,x,y)
        writeList=[rid,CMA,round(x,2),CMA,round(y,2),CMA,t,CMA,self.trackid,"\n"]
        for s in writeList:
            self.tracklog.write(str(s))
        return
        
    # log this entire track to file, assum (id,x,y) in track
    def logTrackNew(self,track):
        if not self.logFlag:
            return
        if track is None:
            print("logTrackNew: No track, skipping.")
            return
        if len(track)==0:
            print("logTrackNew: empty track, skipping.")
            return
        
        status="WAVNlog: logging track, bot="+str(track[0][0])+" track id "+str(self.trackid+1)
        print(status)
        self.logMission(status)
        if len(track)==0:
            print("logTrackNew: empty track, skipping.")
            return
        #print("logTrackNew: ",track)
        self.trackid += 1
        for point in track:
            #print(point)
            if len(point)==3:
                self.logTrackPoint3(point[0],point[1],point[2])
            elif len(point)==4:
                self.logTrackPoint4(point[0],point[1],point[2],point[3])

        return
    

            
    # log the metrics 
    def logMetrics(self,notJustResetFlag=True):
        if not self.logFlag:
            return
        if not notJustResetFlag:
            self.update_time,self.fcl_time,self.findpath_time=[],[],[]
            return
        #print("WAVN: saving metrics ",self.update_time,self.fcl_time,self.findpath_time)
        m1 = sum(self.update_time)/max(1,len(self.update_time))
        m2 = sum(self.fcl_time)/max(1,len(self.fcl_time))
        m3 = sum(self.findpath_time)/max(1,len(self.findpath_time))
        writeList=[]
        for m in self.user_metrics: # can be as many as needed
            writeList.extend([round(m,5),CMA])
        writeList.extend([round(m1,5),CMA,round(m2,10),CMA,round(m3,5),"\n"])
        for s in writeList:
            self.metriclog.write(str(s))
        self.update_time,self.fcl_time,self.findpath_time=[],[],[]
        return
 
    #
    #-------------------------
    # 
    # preload the panocamera with sotred images to save time
    #
    def preload(self,path=WAVN_PRELOAD):
        print("WAVN: Preloading model ",self.modelName," camera views from ",path)
        for r in range(0,self.numRobots):
            rootname = path+"/"+self.modelName+str(r+1)+"Camera"
            bot = self.team[r]
            bot.panocam=[] # delete what was there
            for i in range(6):
                name = rootname+str(i)+".jpg"
                print("Loading ",name)
                image = cv2.imread(name)
                
                bot.panocam.append(copy.deepcopy(image))
            bot.panomoved=False
            bot.lastmethod=1
        return
    #
    # do look around for this robot
    def lookAround(self,r,usingMethod=1):
        #
        #print("wavn lookaround calling malv2 lookaround")
        sm,sft,det,bc_time = self.team[r].lookAround(method=usingMethod)
        #print("wavn lookround gets ",bc_time)
        if bc_time>0: # lookAround doesn't always use BC, so sometimes bc is zero
            #print("Update time added ",bc_time)
            self.update_time.append(bc_time)
        return sm,sft           
  
    #
    # can any other robot see this location
    def anyRobotSees(self,dest,destT):
        #
        print("\nWAVN: anyRobotSees: Checking for a team view of dest.")
        
        bestList,botList=[],[]
        for bot in self.ateam:
            if bot!=self:
                bot.setHome(dest,destT)
                canSee,cam,angle,b =  bot.turn2Home(self.clMethod,move=False)
                r = self.team.index(bot)
                self.logMission("Robot "+str(r)+" sees home: cam="+str(cam)+" match="+str(b))
                if canSee:
                    bestList.append(b)
                    botList.append(bot)
                    print("WAVN: anyRobotSees: team member index {} can see dest.".format(self.team.index(bot)))
                    malv.rospy.sleep(2)
                    bot.spin(0.0) 
                    break # pick the earliest for now
        if len(bestList)>0:
            verybest = min(bestList)
            vbi = bestList.index(verybest)
            bot = botList[vbi]
            r = self.team.index(bot)
            print("\nWAVN: Best dist home view is robot ",r,"\n")
            self.logMission("BEST: Robot "+str(r)+" sees home:  match="+str(verybest))
            return bot,r
        return None,None
    #
    #
    # find a list of common landmarks between bot1 and bot2 if any
    # returns a sorted list, item 0 is the best
    # cache for CL list for efficiency
    # key is "Robot1-Robot2"
    def initCLCache(self):
        self.CLCache = {}
        return
    def setCLCache(self,bot1,bot2,clList):
        key = bot1.modelName+"-"+bot2.modelName
        if not key in self.CLCache:
            self.CLCache[key]=clList
            #print("CLCache: Remember CL list of ",key," is ",clList)
        return
    def getCLCache(self,bot1,bot2):
        key = bot1.modelName+"-"+bot2.modelName
        if key in self.CLCache:
            #print("CLCache: Retrieve CL list of ",key)
            return self.CLCache[key]
        return None
     
     
     
    def findCommonLandmark(self,bot1,bot2,nt=2):
        #
        
        clList = self.getCLCache(bot1,bot2)
        if not clList is None:
            return clList
        r1 = self.team.index(bot1)
        r2 = self.team.index(bot2)
        self.logMission("Find CL bot1="+str(r1)+" bot2="+str(r2 )+"; retries="+str(nt))
        bestm=[]
        numTries=nt
        while len(bestm)==0:
            #
            #print("WAVN: COMMON LANDMARK...")
            bestm=[]
            bestm1 = malv.findCommonLandmark(bot1,bot2,self.clMethod,skipFlag=True)
            for cl in bestm1:
                entry=[ cl[0], cl[1], cl[3] ] # skip angle2
                bestm.append(entry)
            if bot1.lookBothWays:
                bestm2 = malv.findCommonLandmark(bot2,bot1,self.clMethod)
                for cl in bestm2:
                    r_cl3=(cl[3][1],cl[3][0])
                    entry=[ cl[0], cl[2], r_cl3 ] # skip angle1 and reverse the image matches
                    bestm.append(entry)
            
            if numTries<=0:
                #print("WAVN:  COMMON LANDMARK*, returns",bestm)
                break # do CM at least once
            if len(bestm)==0 and numTries>0:
                #print("WAVN: *FAILED COMMON LANDMARK* Looking again..")
                self.logMission("Failed! Comman Landmark Retry")
                bot1.panomoved,bot2.panomoved=True,True # forces a relook
                numTries -= 1
            #
        self.logMission("Find CL bot1="+str(r1)+" bot2="+str(r2)+"; num CL="+str(len(bestm)))
        if len(bestm)>0: # ensure just a list comes back
            bestm = sorted(bestm)
        self.setCLCache(bot1,bot2,bestm)
        return bestm
        
    # 
    # find anybody with a common landmark
    # returns a list of all the robots with CL
    #
    # efficiency common landmark cache
    
    def allPartnersCommonLandmark(self,bot,excludeList=[],nt=2):
        botList=[]
        r1 = self.team.index(bot)
        #print("Collecting all partners of ",bot.modelName," excluding ",excludeList)
        for partner in self.ateam :
            if bot!=partner and not partner.modelName in excludeList: # try for a common landmark
                #print("   Checking if ",partner.modelName," is a partner")
                cl = self.findCommonLandmark(bot,partner,nt=0)
                if len(cl)>0:
                    #print("\nYES ",partner.modelName," is a partner for ",bot.modelName," cl=",cl)
                    r2 = self.team.index(partner)
                    self.logMission("Possible partner for bot "+str(r1)+" is robot "+str(r2))
                    botList.append(partner)
                #else:
                #    print("\nNO ",partner.modelName," is not a partner for ",bot.modelName);
        return botList
                
    #
    # make a synthetic home image from this landmark give image an bb
    # zoom into it 
    def reformatLandmarkAsHome(self,image,bb):
        #
        h,w=image.shape[0],image.shape[1] # image dim
        l,t,r,b = bb
        padding=50
        zoom = image[max(t-padding,0):min(b+padding,h),max(l-padding,0):min(r+padding,w)]
        newhome = malv.cv2.resize(zoom, (h,w))
        #
        malv.cv2.imshow(self.displayName, malv.cv2.resize(newhome,(320,240)))
        malv.cv2.waitKey(0) # wait for ESC
        return zoom

    # use WAVN to send robot r to visual dest maybe not in view
    #
    def sendRobot(self,r,dest,destT):      
        if r>=self.numRobots or r<0:
            print("Robot index specified is not in team.")
            return False
        if dest is None:
            print("No visual destination given.")
            return False
        # DEBUG disagnostics
        if self.visualdebug:
            malv.cv2.imshow(self.displayName, malv.cv2.resize(dest,(320,240)))
            malv.cv2.waitKey(0) # wait for ESC
        bot = self.team[r] # robot to be moved
        atHome=False
        # main WAVN loop
        maxSteps=3
        self.logMission("Send to distant home, bot="+str(r))
        success=False
        if self.simFlag:
            tscale=0.35 # simulation
            dscale=3
        else:
            tscale=0.08 # small lab setup
            dscale=0.3
        while not atHome and maxSteps>0:
            rFactor = 1.2*(3.0/maxSteps)
            print("WAVN: Robot ",r," looking for home, rfactor=",rFactor,"=>homeT=",destT*rFactor," method=",self.clMethod)
            bot.setHome(dest,destT*rFactor,self.clMethod)
            found,cam,angle,best = bot.turn2Home(self.clMethod)
            self.logMission("Robot "+str(r)+" sees home? "+str(found)+" cam="+str(cam)+" match="+str(best))
            #ch=input("Continue?")
            if found:
                print("WAVN: home is in view")
                #bot.goHome(offsetY=150)
                self.logMission("FINAL homing bot "+str(r))

                success,track=bot.zipHome(tscale)
                self.logTrackNew(track)
                track = bot.approach(dscale)
                self.logTrackNew(track)
                self.logMission("DONE with success="+str(success))
                atHome=True
            elif maxSteps>1: # home is not immediately viewable
                print("\nWAVN: home is *NOT* in view\n")
                partner,_ = self.anyRobotSees(dest,destT)
                if partner==None:
                    print("WAVN: no one else can see this destination either.")
                    self.logMission("No FINAL partner identified. FAILED.")
                    return False
                #exit() # stop after first step
                # find a sorted list of common landmarks with partner
                cl = self.findCommonLandmark(bot,partner)
                if len(cl)==0: # no common landmarks found with final partner
                    print("No common landmarks with final prtner")
                    self.logMission("No CL with final partner, looking for intermediates.")
                    #ch=input("continue?")
                    # find an intermediate partner
                    partners = self.allPartnersCommonLandmark(partner,[],nt=2)
                    
                    for partner in partners:
                        cl = self.findCommonLandmark(bot,partner)
                        if len(cl)>0:
                            break
                    if len(cl)==0:
                        print("WAVN: No common landmarks with intermediate partner")
                        print("WAVN: full search for landmarks not implemented yet.")
                        self.logMission("No INTERMEDIATE partner identified. FAILED.")
                        return False
                #pick the best common landmark 
                print("WAVN: CL=",cl)
                #ch = input("Continue?")
                angle=cl[0][1]
                dMatch=cl[0][2] # robot1 and robot 2 panorama indices
                d1 = bot.panodet[ int(dMatch[0]) ] # target as seen by robot 1
                d2 = partner.panodet[ int(dMatch[1]) ] # target as seen by robot 2
                print("  WAVN: Robot 1 sees: ",d1)
                print("  WAVN: Robot 2 sees: ",d2)
                #exit() # stop after second stepmalv
                #print("WAVN: Turning to common landmark ",angle)
                #bot.spin((3.14159/180)*angle)
                #bot.look(turnFlag=False) # show the common landmark as seen by robot bot1
                wayhome= bot.panocam[ int(dMatch[0]) ] # target as seen by robot 2
                #wayhome= partner.panocam[ int(dMatch[1]) ] # target as seen by robot 2
                #wayhome = self.reformatLandmarkAsHome(waypoint,d1[2]) # change the distant cl to a closeup home, d1[2]=bb
                bot.setHome(wayhome)
                print("MALV: homing to a Common landmark.")
                self.logMission("Homing to a Common Landmark on cam="+str(dMatch[0])+" at angle="+str(angle))
                bot.spin((3.14159/180)*angle)
                #bot.zip(2.5)
                #bot.spin((3.14159/180)*angle)
                #bot.goHome(offsetY=150,offsetB=-20)
                success,track=bot.zipHome(tscale)
                self.logTrackNew(track)
                track = bot.approach(dscale)
                self.logTrackNew(track)
                print("MALV: Robot at common landmark: returns "+str(success))
                self.logMission("DONE. At Intemediate CL")
                #bot.debug_showlookaround=True
                #exit() # stop after the third step
            #end of IF
            maxSteps -= 1
        #end of while not at home
        return atHome
        
    # functions for WAVNsearch
    #
    
    
    
    # goal function
    # efficiency functions for all robots
    
    def initGoalCache(self):
        self.goalCache = {}
        return
    def setGoalCache(self,key,flag):
        if not key in self.goalCache:
            self.goalCache[key]=flag
            #print("goalCache: Remember can-see-goal of ",key," is ",flag)
        return
    def getGoalCache(self,key):
        if key in self.goalCache:
            #print("successorCache: Retrieve can-see-goal of ",key)
            return self.goalCache[key]
        return None
          
    def goalReached(self,bot):
        if bot.modelName in self.goalCache:
            return self.getGoalCache(bot.modelName)
        maxSteps=3 # initial conditions
        rFactor = 1# 1.05*(3.0/maxSteps)
        dest = self.goalDest
        destT = self.goalDestT
        #print("WAVN: GoalReached? Robot ",bot.modelName," looking for home, rfactor=",
        #       rFactor,"=>homeT=",destT*rFactor," method=",self.clMethod)
        bot.setHome(dest,destT*rFactor,self.clMethod)
        found,cam,angle,best = bot.turn2Home(self.clMethod,repeat=0,move=False)
        #print("Goalreached? returns ",found,"\n")
        self.setGoalCache(bot.modelName,found)
        return found,dest
    
    # all successors function
    # returns a list [ succ ]
    # succ = [ otherbot, panodet, image ]
    #
    # efficiency functions for all ssuccssors
    
    def initSuccessorCache(self):
        self.successorCache = {}
        return
    def setSuccessorCache(self,key,list):
        if not key in self.successorCache:
            self.successorCache[key]=list
            #print("successorCache: Remember partners of ",key)
        return
    def getSuccessorCache(self,key):
        if key in self.successorCache:
            #print("successorCache: Retrieve partners of ",key)
            return self.successorCache[key]
        return None
        
    def allSuccessors(self,bot,excludeList=[]):
         #print("All successors of being gathered",bot.modelName) 
         if bot.modelName in self.successorCache:
             return self.getSuccessorCache(bot.modelName)
         s = []
         partners = self.allPartnersCommonLandmark(bot,excludeList,nt=0)
         # 
         #     
         for partner in partners:
             startT = tm.time()
             cl = self.findCommonLandmark(bot,partner,nt=0)
             endT = tm.time()
             self.fcl_time.append(endT-startT) # add metric for update
              # cl a list of each common landmark [modBestvalue,angle2,dMatch] - whole image anyway
             if len(cl)>0:
                 #print("Successors of ",bot.modelName," with ",partner.modelName)
                 for lm in cl: #each landmark
                     angle=lm[1]
                     dMatch=lm[2] # robot1 and robot 2 panorama indices
                     d1 = bot.panodet[ int(dMatch[0]) ] # target as seen by robot 1
                     d2 = partner.panodet[ int(dMatch[1]) ] # target as seen by robot 2
                     #print("  WAVN: Robot ",bot.modelName," sees: ",d1)
                     #print("   and WAVN: Robot ",partner.modelName," sees: ",d2)
                     wayhome= bot.panocam[ int(dMatch[0]) ] # target as seen by robot 2
                     #wayhome= partner.panocam[ int(dMatch[1]) ] # target as seen by robot 2
                     state = (partner, d1, wayhome)
                     s.append(state)
         #
         self.setSuccessorCache(bot.modelName,s)
         return  s
         
         
    # findPath function
    def findPath(self,bot,dest,destT):
          path = []
          print("Find path begins.")
          startState = (bot,[],[])
          startNode = (startState,0,[]) # d has to be 0 for 1 step paths
          fringe= [startNode]
          self.goalDest=dest
          self.goalDestT=destT
          goalFn = self.goalReached
          succFn = self.allSuccessors
          self.initSuccessorCache() # remember intermediate results just for this one search
          self.initGoalCache() # ditto
          self.initCLCache()
          startT=tm.time()
          path,d,succeed = treesearch.search(fringe,goalFn,succFn)
          endT=tm.time()
          self.findpath_time.append(endT-startT)
          #path.append( ([],dest) )
          status="findPath: "+str(succeed)+" search d="+str(d)+" |path|="+str(len(path))
          
          print(status)
          self.logMission(status)
 
          return succeed,path
          
    # executePath function
    def executePath(self,bot,path,exeFlag=True):
          flag = False
          ctr=0 # step ctr in path
          print("Execute is writing image seq")
          for step in path:
              panodet,image,_=step
              fname="imageseq"+str(self.findPathCtr)+"-"+str(ctr)+".jpg"
              cv2.imwrite(fname,cv2.resize(image,(640,480)))
              ctr += 1
          self.findPathCtr += 1 # new path number
          if not exeFlag:
              print("No robot motion will be requested")
              return True
          
          status="executePath to distant home, bot="+str(bot.modelName)
          maxSteps=3 # initial conditionsctr=0
          print(status)
          self.logMission(status)
          if self.simFlag:
              tscale=0.4 # simulation
              dscale=5
          else:
              tscale=0.08 # small lab setup
              dscale=0.3
          ctr=0
          for step in path:
              panodet,image=step
              destT = self.goalDestT    
              rFactor = 1 #1.05*(3.0/(maxSteps-ctr))
              status="WAVN executePath: Robot "+str(bot.modelName)+" step="+str(path.index(step)+1)+" looking for home, rfactor="+       str(rFactor)+"=>homeT="+str(destT*rFactor)+" method="+str(self.clMethod)
              print(status)
              self.logMission(status)
              bot.setHome(image,destT*rFactor,self.clMethod)
              found,cam,angle,best = bot.turn2Home(self.clMethod)
              if not found:
                  status="Next target not found in a first lookaround, going into spiral"
                  print(status)
                  self.logMission(status)
                  spiralSize=5 # how any angles in the regular polygon
                  spiralLength=5 # how long in meters each side of polygon
                  for spiralStep in range(spiralSize):
                      angle = (2.0*3.14159/float(spiralSize))*spiralStep
                      status="Spiral step "+str(spiralStep+1)+": yaw rad="+str(bot.Pose[2])+" and turning to rad="+str(angle)
                      print(status)
                      self.logMission(status)
                      bot.spin(angle)
                      bot.zip(spiralLength)
                      found,cam,angle,best = bot.turn2Home(self.clMethod)
                      if found:
                          status="Target found during spiral step "+str(spiralStep)
                          print(status)
                          self.logMission(status)
                          break 
                  if not found:
                      print("Execute fails at step ",ctr)
                      return False
              self.logMission("Homing to a Common Landmark on cam="+str(cam)+" at angle="+str(angle))
              #bot.spin((3.14159/180)*angle)
              #bot.zip(2.5)
              #bot.spin((3.14159/180)*angle)
              #bot.setHome(image,destT*rFactor,self.clMethod)
              homingScFactor = tscale/bot.home_yoloscale # established 0.4 as desired scale
              track,success=bot.goHomeNew(offsetY=homingScFactor,offsetB=0)
              #success,track=bot.zipHome(tscale)
              self.logTrackNew(track)
              track = bot.approach(dscale)
              self.logTrackNew(track)
              status="executePath: DONE. At Intemediate/final landmark"+str(ctr)+" success? "+str(success)
              print(status)
              self.logMission(status)
              ctr +=1
 
          return flag
        
    #endof WAVN Class      
        
#-----------------------------
print("WAVN.py imported")
if __name__ == '__main__':
      
    print("WAVN Experiment; Gazebo BC test")
    # initial positions to put the robots at
    P1=[5.8,4.5,-90]
    P2=[-6.1,4.5,-90]
    
    modelName='T'
    if len(sys.argv)>1: # expect model argument
        modelName=sys.argv[1]
        
    print("Model is *"+modelName+"*") # asterisks help see any extra spaces
    
    #wavn = WAVN() # leave robot team where it is
    wavn = WAVN(initP=[P1,P2],modelName=modelName) # make the wide area visual navigation robot team, just two
    # 'P' is pioneer robot model, and 'T' is turtlebot3 robot model (Waffle or Pi selected by Gazebo)


    # just seeing what landmarks are visible
    #for r in [0,1]:
    #  wavn.team[r].lookAround(method=1)
    #exit()


    # testing zipHome on its own
    #wavn.team[0].spin( math.radians(-154.0) )
    #wavn.team[0].zip(2.5)
    #wavn.team[0].spin( math.radians(-154.0) )
    #wavn.team[0].setHome()
    #if wavn.team[0].zipHome(50):
    #    wavn.team[0].approach(6)
    #exit()

    #begin WAVN by loading final home target
    homeName="/home/labaccount/ROS/Homing/WAVNviews/"+modelName+"2Camera5.jpg"
    print("** Loading final target home image "+homeName)
    home = malv.cv2.imread(homeName)
    
    malv.globalYolo.rejectClasses = ["Plant","Tree"] # don't see all the trees

    # ask robot 0 to go to this location
    robotName=0
    success = wavn.sendRobot(robotName,home)

    # report on the WAVN experiment result
    if success:
        print("Robot {} now at target location.".format(robotName))
    else:
        print("Robot {} unable to reach target location.".format(robotName))
    







