#
# Visual homing for Turtlebot3
# Using the ALV algorith and SIFT features
# and Yolo.
#
# c dml 2020
#
# This version (F201) being used to test UCIC
# in simulation.
# Seven methods of UCIC being tested: 
# - 3 Yolo methods (WI, 2 BB, 3BB)
# - 4 SIFT methods (WI, 1/2I L/T, 13I L/T)
# for SPIE UST22 paper
#
# This version modified to include improved
# homing functions 2/22
#
# This version modified for WAVN/BC experiments
# dml 3/22
# added zipHome etc and WAVN experiments works well with this 3/22
# regular homing also fixed .. need to use SAME size home/current
#
#
# This version modified for physical robot expirements, TR and PR, and to call
# BC when necessary
# dml 9/22
#
# version modified for all 12 long path tests, homing from SPIEHoming etc
# dml 6/23
#
# version includes construction of a real panorama; not used
# dml 7/23
#
# version include superpoint/superglue tests
# camera files now saved to ./Camera for ease
# dml 7/22
#
# version modified for depth homing
# and depth camera on P3
# dml 3/25
#
# version copied to CEBdrone

import math
import random
import time
import statistics as st
import itertools as it # for cross product stuff
import sys
import copy # for deepcopy
from collections import namedtuple # to define structured types

random.seed() # initialize the random module

import rospy # ROS module

# ROS message definitions
#
from geometry_msgs.msg import Twist      # ROS Twist message
from nav_msgs.msg import Odometry        # ROS Pose message
from sensor_msgs.msg import LaserScan    # ROS laser msg
from tf.transformations import quaternion_about_axis, euler_from_quaternion
from sensor_msgs.msg import JointState       # ROS DP PTU command


# Useful additional modules
#
import numpy as np
import pandas as pd
import pickle # byte encoded writing
import UCIClog as lg
import wavn
from scipy import optimize # for linear_sum_assignment/hungarian

log = None # global log variable

# OpenCV module
#
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
#from sensor_msgs.msg import CompressedImage


# 
# yolo
#
import darkyololib as dy # thats our own yolo library with darknet impl not opencv
globalYolo = dy.darkYolo(True) # just one GPU so needs to be global

#----------------------------------
# Gazebo back door!
#
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, SetModelState
_get_model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
_set_model_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

# added 3/25 to control the camera  link for panning the camera in simulation
from gazebo_msgs.msg import LinkState
from gazebo_msgs.srv import GetLinkState, SetLinkState
_get_link_state = rospy.ServiceProxy('/gazebo/get_link_state', GetLinkState)
_set_link_state = rospy.ServiceProxy('/gazebo/set_link_state', SetLinkState)
#-----------------------------------
# ORIGINAL Blockchain
#
#from simulation.blockchain_simulation import RetrievePanoramicView, UpdatePanoramicView, initialize_blockchain, save_metrics
#bc_mstart = time.time()

#initialize_blockchain()

#-----------------------------------
# IROS Blockchain
#
sys.path.append('./simulationValidate')
from simulationValidate.blockchain_simulation import RetrievePanoramicView, UpdatePanoramicView, initialize_blockchain
bc_mstart = time.time()

initialize_blockchain()

def bcmission_start():
    global bc_mstart
    print("BC Mission started")
    bc_mstart = time.time()
    return
    
def bcmission_end(modelName):
    bc_mend = time.time()
    #save_metrics(modelName, "mission", bc_mend - bc_mstart)
    print("BC Mission ended")
    return
  
# Global dictionary to save the common landmarks since Lesther's code did not
# key convention: "robot1"-"robot2"

def makeCLKey(botname1,botname2):
    return botname1+"-"+botname2
    
gCLDict ={}  

def initCLDict():
    global gCLDict
    gCLDict ={}
    return
    
def invalidateCLDict(bot):
    for key in list(gCLDict):
        if bot in key:
            gCLDict.pop(key) 
    return
    
def inCLDict(bot1,bot2):
    global gCLDict
    key = makeCLKey(bot1,bot2)
    return key in gCLDict
    
def setCLDict(bot1,bot2,clList):
    global gCLDict
    key = makeCLKey(bot1,bot2)
    gCLDict[key]=clList
    return
    
def getCLDict(bot1,bot2):
    global gCLDict
    key = makeCLKey(bot1,bot2)
    if not key in gCLDict:
        return None
    else:
        return gCLDict[key]
        
 #-------------------------------------------------------------       
 
     
#-------------------------------------
# make a panorama
# 
sys.path.append('./Panorama')
from Panorama.multiplepanorama import makePanoramaFromImageList # args=modelName,ImageList, ret panorama
#

#------------------------------------
# Super point super glue

import torch

from Superglue.SuperGluePretrainedNetwork.models.matching import Matching
from Superglue.SuperGluePretrainedNetwork.models.utils import (compute_pose_error, compute_epipolar_error,
                          estimate_pose, make_matching_plot,
                          error_colormap, AverageTimer, pose_auc, read_image,
                          rotate_intrinsics, rotate_pose_inplane,
                          scale_intrinsics,frame2tensor)
torch.set_grad_enabled(False)

#-------------------------------------
# depth smoothing
import smoothdepth as sd

#-------------------------------------

BBType = namedtuple("BBType",["left","top","right","bottom"])

#-----------------------------------
#
# Main class is ALVbot, member functions for control of one robot
# The class functions as a single ROS name
#
# Callbacks
# def callback_Shutdown(self):
# def callback_Pose(self,msg):
# def callback_Image(self,img):
# def callback_Laser(self,msg):
#
# Motion control
# def setVel(self,vl=0.0,va=0.0):
# def goto(self,x,y):
# def spin(self,target_angle):
#
# SIF/ALV Image Analysis
# def drawMatchesKnnVertical(self, ...):
# def siftImage(self,image):
# def convertKPangle(self, ...):
# def efficientAngle(self, turn_angle):
# def SIFT_ALV(self, ...):
# def getReturnALV(self, ...):
#
# Many other functions as well
#

#----------------------------------------------


referenceFrame = 'world' # ROS world reference frame
modelName = ''           # no default name

# test range function is convenient for making BBxes
def testRange(minqx,maxqx,qx):
    # adjust min/max range values based on data qx
    if minqx>qx:
        minqx=qx
    if maxqx<qx:
        maxqx=qx
    return minqx,maxqx

# ALV Class
#
class ALVbot():
        
    # Set up ALV member variables
    # Publishers etc
    #
    #model names
    # T for turtlebot simulation could be Tn
    #TR for real turtlebot, could be TRn
    #P  for pioneer simulation could be Pn
    #PR for real pioneer, could be PRn
    #
    # simFlag=T/F whether this is simulation or real
    # bcFlag=T/F whether to call the BC code for storing/retreiving video
    #
    def __init__(self, modelName=modelName, reference_frame=referenceFrame, rate=10,simFlag=True,bcFlag=False):
        # initiliaze all
        self.simFlag = simFlag # simulation or real
        self.bcFlag=bcFlag # use BC or not
        self.bcValidateFlag=False # use the validation version of BC or not
        
        self.rFlag = False # for a real robot, don't talk with the robot/camera, just use stored files (TR=FALSE, SIM=TRUE)
            
        if bcFlag and modelName!="Dummmy":
            initialize_blockchain()
        #
        if modelName!="Dummmy":
            rospy.on_shutdown(self.callback_Shutdown)  # shutdown has a 2 second delay
            rospy.loginfo("Robot "+modelName+": To stop Robot CTRL + C")
            print("simFlag is:",simFlag)
            print("bcFlag is:",bcFlag)

        #referenceFrame
        rospy.on_shutdown(self.callback_Shutdown)      
        # set up camera image transfer and callback
        self.cvBridge = CvBridge()
        savedModelName=modelName #need to modify the name for Physical robot, so save and restore
        self.modelName = modelName
        if modelName[0:2]=="PR":  # Real pioneer robot
            newmodelName="P"+modelName[2] # actual topic name has no R in it
            self.cameraImage= Image() # should do for TR as well for conevience of launch
            self.cameraDepth = Image()
            #self.cropped_depth_image=Image()
            self.imageTopic= newmodelName +'/camera/color/image_raw/'
            self.depthTopic = newmodelName + '/camera/depth/image_rect_raw'
            self.ptuCmdTopic = newmodelName +'/ptu/cmd'
            self.ptuPosTopic = newmodelName + '_joint_states' # this is terrible naming
            self.ptu=(0,0)
            self.default_tilt=-10.0 # degrees
            self.panImageList=[ Image() ]*6
            self.ptuCapture=False
            #print("Setting up PTU",self.ptuPosTopic,self.ptuCmdTopic)
            print("Depth topic: ",self.depthTopic)
            self.ptu_pub = rospy.Publisher(self.ptuCmdTopic, JointState, queue_size=10)
            self.ptu_sub = rospy.Subscriber(self.ptuPosTopic, JointState, self.ptuCallback)
            self.depth_sub = rospy.Subscriber(self.depthTopic, Image, self.callback_depth)
            #print(self.ptu_pub,self.ptu_sub)
            modelName = newmodelName+'/RosAria' # ugly but reduces code; is why we saved the namespinLink
            #
        elif modelName[0:2]=="TR": # Real turtlebot robot
            self.cameraImage = Image()
            self.imageTopic = modelName+'/raspicam_node/image_raw' # Gazebo: /camera/rgb/image_raw'
        else: # simulated robot, 3/25 Modified to includ edepth
            self.cameraImage = Image()
            self.depthImage = None # Image()
            self.imageTopic = modelName+'/camera/color/image_raw'
            self.depthTopic = modelName+'/camera/depth/image_raw'
            if modelName !="Dummy":
                self.depth_sub = rospy.Subscriber(self.depthTopic, Image, self.callback_depth)
            self.default_tilt=0.0
        print("MALV: image topic:",self.imageTopic,self.depthTopic) # for diagnostics
        if modelName !="Dummy":
            self.image_sub = rospy.Subscriber(self.imageTopic,Image,self.callback_Image)
        if modelName[0]=="T": # real or simulated turtlebot
            self.depthImage = None # flag that there is no depth info for these robots
        # set up velocity publishing
        self.motionTopic=modelName+'/cmd_vel'
        self.vel_pub = rospy.Publisher(self.motionTopic, Twist, queue_size=1)
        referenceFrame
        # set up laser callback and emergency 'bumper' sensors
        if modelName[0]=='T': 
            self.laserTopic=modelName+'/scan'
        elif modelName[0]=='P':
            self.laserTopic=modelName+'/hokuyo_scan'
        else:
            print("Unknown Model name ",modelName)
            self.laserTopic=modelName+'/sspinLinkcan'

        self.bumpLeft=False
        self.bumpRight=False
        self.bumpFront=False
        
        if simFlag: # should be set depending on the real robot experiment
            self.tooClose = 2.0  #meters
        else:
            self.tooClose = 0.15  #meters
       
        self.laserReadings=[]
        self.scan_sub = rospy.Subscriber(self.laserTopic, LaserScan, self.callback_Laser)
        # set up odometry callback
        self.Pose =[0,0,0]
        if modelName[0]=='T': 
            self.poseTopic=modelName+'/odom'
        elif modelName[0]=='P':
            self.poseTopic=modelName+'/pose'
        else:
            print("Unknown Model name ",modelName)
            self.poseTopic=modelName+'/odom'
            
        # restore the original model name now
        modelName=savedModelName      
        self.pose_sub = rospy.Subscriber(self.poseTopic, Odometry, self.callback_Pose)

        self._relative_position = [0.0,0.0]
        self._relative_angle = 0.0
        self._relative_roll = 0.0
       
        # member variables used in ALV SIFT processing
        self.usedetector="SPSG" #"ORB" # "SURF" # "SIFT" # 
        self.orb = cv2.ORB_create()
        #self.sift = cv2.SIFT_create() # cv2.xfeatures2d.SIFT_create()
        #self.surf = cv2.xfeatures2d.SURF_create()
        self.sift_similarity = 0.7 # lowes ratio filter 
        self.sift_minmatches = 10 # 4 min number for ransac; synthetic images give low # matches
        self.sift_rerror = 7
        # range 1 to 10
        self.siftmatch = 200 # good threshold for CL matchingreferenceFrame
        self.orbmatch = 45#55
        self.surfmatch = 100
        #Superpoint/superglue
        config = { # defaults from the match_pairs.py program
        'superpoint': {
            'nms_radius': 4,#opt.nms_radius,
            'keypoint_threshold': 0.005, #opt.keypoint_threshold,
            'max_keypoints': 1024 #opt.max_keypoints
         },
         'superglue': {
            'weights': 'indoor',#opt.superglue, can change from indoor to outdoor
            'sinkhorn_iterations': 20, #opt.sinkhorn_iterations,
            'match_threshold': 0.2 #opt.match_threshold,
         }
        }
        self.spsg_config = config
        self.spsg_device = 'cuda' # gpu used for yolo
        self.spsg_matching = Matching(self.spsg_config).eval().to(self.spsg_device)
        self.spsg_match = 72 #range 0 to 100 distance goodness, smaller better
        if not self.simFlag:
            self.spsg_match = 45
        
        self.acmatch = 1E-5 # color difference
        self.lookBothWays = False # in find common landmark, check both?
        # DEBUG flags
        self.debug_showmatching = True
        self.debug_savecamera = True # save cameras in lookaround
        self.debug_showlookaround = False  # so all camera in lookaround
        self.debug_showmask = False # show mask in processCamera
        self.debug_homingwindow = False # sho the homing window
        self.debug_drawbb = False # draw yolo BB
        self.debug_showturn2home = False
        self.output_resolution =(320,240) #(640,480)
        
        self._home_position = [0.0,0.0] # if known, for testing
        self._full_homingALV = []
        self._homingALV = []
        self._currentALV = []
        self._home_sift_tuple = [None, None, None]
        self.defaultHome = 55
        self.homeThreshold = self.defaultHome
        self.homeWobble=0 # used in relocate target
        self.homeWobbleCount=0
        # set by setHome
        
        # dml 3/15/21 can we mask any possible false alarm features
        self.feature_blocked =[] # a list of blocked feaure ireferenceFrameds
        self.learn_blocked=False # enable adding features to blocked list
        #
        self._home_image = None # good to store for shape comparison
        self._curr_sift_tuple = [None, None, None]
        self._curr_image = None
        
        self.goodness = 1000 # goodness of SIFT match, 1000 is a bad match
        self.inliers = 0 # how many RANSAC inliers
        
        # these are probably not used
        self._homing_angle = 0.0
        self._homing_traversal = []
        self._pos_reason = 'None'
        self._angle_reason = 'None'
        self._target = None
        self._camera_updated = True
        self.log = {'position':[], 'angle':[], 'target':[], 'time':[]}
        self._error = 0
        
        #self.lookaround_angles=[0,60,120,180, -60, -120]
        #Since FOV is 60, this set of images hasno overlap
        self.lookaround_angles=[-120, -60, 0, 60, 120, 180]
        #self.lookaround_angles=[-120, -100, -80, -60, -40, -20, 0, 20, 40, 60, 80, 100, 120, 140, 160, 180]
        #Since FOV is 60, this set of angles means we overlap images 50%
        self.panocam  =[]   # images taken in the last panorama
        self.panosift =[]   # sift processing for those images (fct,des)
        self.panomoved=False # True means panorama is out of date
        self.lastmethod = -1 # lookaround metho dused the last time
        self.home_yoloclass = None # class seen inhome image
        self.home_yoloscale = None
        self.last_yoloclass = None # class seen in last yolo
        self.last_yoloscale=0.0
        self.matchImages=[0]*3*len(self.lookaround_angles) # maximum size
        self.panDepthImageList =[0]*len(self.lookaround_angles) # maximum size
        #
        self.yolo = globalYolo # The Yolo detector
        self.panodet =[] # detections in the panorama
        
        # Back door to Gazebo
        if modelName[0]=='T' and simFlag: 
            self.get_model_state = _get_model_state('turtlebot3_waffle'+modelName[-1], referenceFrame)
            self.get_pan_link_state=None
        elif modelName[0]=='P'and simFlag:
            self.get_model_state = _get_model_state('Pioneer3at'+modelName[-1], referenceFrame)
            # added 3/25 to control panning the camera link
            self.get_pan_link_state = _get_link_state('Pioneer3at'+modelName[-1]+'::camera_link', referenceFrame)
            self.pan_link = self.get_pan_link_state.link_state
            self.pan_link_init = 0.0 #self.loadLinkState() # radians, inital value of pan link
            self.spinLinkState(self.loadModelState())
            self.default_tilt = 0.0 # degrees
            print("Simulated P3 Pan unit: initial angle:",self.pan_link_init,np.degrees(self.pan_link_init))
        else:
            print("Unknown Gazebo Model name - real robot?",modelName)
        if self.modelName!="Dummy":
            self.model_state = ModelState()
        
        # set the robot to stationary
        self.rate=rate
        self.modelName=modelName
        print("Validating ROS time....")
        now = rospy.get_rostime()
        while now==0:
            now = rospy.get_rostime()
            time.sleep(1)
        print("ROS time validated")
        if self.modelName!="Dummy": # avoid the 2 second delay
            print("Robot *"+modelName+"* Started...") # asterisks help see extra spaces etc
            rospy.sleep(5)
            self.setVel(0.0,0.0)
        self.shutdown=False
        print("ALVBot init ends.")
        return
    
    #----------------------------------------------------
    # Gazebo back door functions
    #
    #
    def loadModelState(self):
        if not self.simFlag:
            return
        self.model_state = ModelState()
        rospy.wait_for_service('/gazebo/get_model_state')
        self.model_state.pose = self.get_model_state.pose
        self.model_state.twist = self.get_model_state.twist
        self.model_state.reference_frame = referenceFrame
        if self.modelName[0]=='T':
            self.model_state.model_name = 'turtlebot3_waffle'+self.modelName[-1]
        elif self.modelName[0]=='P':
            self.model_state.model_name = 'Pioneer3at'+self.modelName[-1]
        else:
            print("LoadModelState: Unknown gazebo model name: ",self.modelName,"*"+self.modelName[0]+"*")
        orient = self.model_state.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        #print("loadModelState: ",self.model_state.pose.position.x,self.model_state.pose.position.y)
        return yaw

    # pan link
    # sets member variables for  pose/orientation, returns yaw
    def loadLinkState(self):
        if not self.simFlag:
            return
        self.get_pan_link_state = _get_link_state('Pioneer3at'+self.modelName[-1]+'::camera_link', referenceFrame)
        rospy.wait_for_service('/gazebo/get_link_state')
        self.pan_link.pose = self.get_pan_link_state.link_state.pose
        self.pan_link.twist = self.get_pan_link_state.link_state.twist
        orient = self.pan_link.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        #print("loadLinkState: ",self.pan_link.pose.position.x,self.pan_link.pose.position.y)
        self.ptu=(np.degrees(yaw),0)
        return yaw

    # stores the model pose and orientation to gazebmo
    def storeModelState(self):
        if not self.simFlag:
            return
        rospy.wait_for_service('/gazebo/set_model_state')
        _set_model_state(self.model_state)
        #print("storeModelState: ",self.model_state.pose.position.x,self.model_state.pose.position.y)
        return

    #stores the pan_link pos and orn to gazebo
    def storeLinkState(self):
        if not self.simFlag:
            return
        self.get_pan_link_state.link_state=self.pan_link
        _set_link_state(self.pan_link)
        rospy.wait_for_service('/gazebo/set_link_state')
        #print("storLinklState: ",self.pan_link.pose.position.x,self.pan_link.pose.position.y)
        return


    def spinModelState(self,angle): # angle in radians
        if not self.simFlag:
            #print("SpinModelState defaulting to physical Spin")
            return self.spin(angle)
        if self.modelName=="Dummy":
            print("SpinModelState defaulting to nothing for Dummy")
            return 
        self.loadModelState() # update the self.model_state variable
        #change the angle
        self.model_state.pose.position.x = self.Pose[0]
        self.model_state.pose.position.y = self.Pose[1]
        self.model_state.pose.position.z = 0.0 # -0.01 #self.Pose[2]
        orient = self.model_state.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        yaw = angle
        quat = quaternion_about_axis(yaw, (0, 0, 1))
        # assumes no roll or tilt
        self.model_state.pose.orientation.x = quat[0]
        self.model_state.pose.orientation.y = quat[1]
        self.model_state.pose.orientation.z = quat[2]
        self.model_state.pose.orientation.w = quat[3]
        self.storeModelState() # tell gazebo to do this
        self.ptu=(np.degrees(angle),0)
        rospy.sleep(1)
        print("spinModelState: ",self.loadModelState()*(180.0/math.pi))
        return

    #spins the pan link
    def spinLinkState(self,angle): # angle in radians
        if not self.simFlag:
            #print("SpinLinkState defaulting to physical Spin")
            seq=1
            self.sendPTcommand(0,self.default_tilt,seq,vel=0.5)
            return angle
        if self.modelName=="Dummy":
            print("SpinLinkState defaulting to nothing for Dummy")
            return
        self.loadLinkState() # update the self.model_state variable
        #change the angle
        orient = self.pan_link.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        yaw = angle
        quat = quaternion_about_axis(yaw, (0, 0, 1))
        # assumes no roll or tilt
        self.pan_link.pose.orientation.x = quat[0]
        self.pan_link.pose.orientation.y = quat[1]
        self.pan_link.pose.orientation.z = quat[2]
        self.pan_link.pose.orientation.w = quat[3]
        self.storeLinkState() # tell gazebo to do this
        #rospy.sleep(1)
        return

        
    def poseModelState(self,x,y,angle): # angle in radians
        if not self.simFlag:
            return
        self.loadModelState() # update the self.model_state variable
        #change the angle
        pos = self.model_state.pose.position
        pos.x, pos.y, pos.z = x, y, 0.0 #-0.01
        orient = self.model_state.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        yaw = angle
        quat = quaternion_about_axis(yaw, (0, 0, 1))
        # assumes no roll or tilt
        self.model_state.pose.orientation.x = quat[0]
        self.model_state.pose.orientation.y = quat[1]
        self.model_state.pose.orientation.z = quat[2]
        self.model_state.pose.orientation.w = quat[3]
        self.storeModelState() # tell gazebo to do this
        self.panomoved=True
        rospy.sleep(1)
        return

    

    #--------------------------------------------------------
    
    # default system shutdown
    def callback_Shutdown(self):
        '''Called with a ^C'''
        if self.shutdown:
            return
        self.shutdown=True
        print("Shutting down ",self.modelName)
        msg = Twist()
        msg.angular.z=0.0
        msg.linear.x=0.0
        self.vel_pub.publish(msg) 
        rospy.sleep(2)
        
        return
    
    #Callback for odometry
    def callback_Pose(self,msg):
        orient = msg.pose.pose.orientation
        quat = [axis for axis in [orient.x, orient.y, orient.z, orient.w]]
        (roll,pitch,yaw)=euler_from_quaternion(quat)
        self.Pose[0]= msg.pose.pose.position.x
        self.Pose[1]= msg.pose.pose.position.y
        self.Pose[2]= yaw
        return
    
    #convenience function to set the velocity
    def setVel(self,vl=0.0,va=0.0):
        msg = Twist()
        msg.linear.x=vl
        self.panomoved = self.panomoved or vl!=0 # only linear vel matters
        msg.linear.y,msg.linear.z=0.0,0.0
        msg.angular.z=va
        msg.angular.x,msg.angular.y=0.0,0.0
        self.vel_pub.publish(msg)
        return
    
    #Callback to store the latest image
    def callback_Image(self,img):
        '''Called automatically for each new image'''
        #print("image callback") 
        self.cameraImage = self.cvBridge.imgmsg_to_cv2(img, "bgr8")
        return
        
    def callback_depth(self,img):
        im = self.cvBridge.imgmsg_to_cv2(img, "passthrough")
        if self.modelName[0:2]=='PR':
            #color image offsets
            y1, y2, x1, x2 = 90, 392, 90, 515
            roi= im[y1:y2, x1:x2]
            im_aligned = cv2.resize(roi, (im.shape[1], im.shape[0]))
            self.depthImage= cv2.GaussianBlur(im_aligned,(5,5),0)
            #_,self.depthImage,_ = sd.smooth_depth(im_aligned)
        else:
            self.depthImage=im # cv2.convertScaleAbs(im)
        return
    
    
    #Callback to process laser data, sets the bumpers
    # turtlebot laser is 360 rays, with 0 in front
    # hokoyu laser is 1080 rays with 540 in front
    # same left/right logic works for both
    # bump left means turn left to avoid bump
    def callback_Laser(self,msg):
        '''Call back function for laser range data'''
        turtlebot = 360.0
        hokoyu = 1080.0
        center = 0     # laser reading directly in front of robot
        width = 45     # bumper zone cone half angle
        frontZone = 5 #  right in front
        if self.modelName[0]=='P':
            center = int(hokoyu/2)
            width =int(width* hokoyu/turtlebot)
        self.laserReadings = msg.ranges
        mind = min(msg.ranges)
        mini = msg.ranges.index(mind)
        #if mind!=0:
        #    print(len(msg.ranges)," Min index ",mini," val ",mind)
        # Implement the primitive bump sensors
        self.bumpLeft,self.bumpRight,self.bumpFront=False,False,False
        for i in range(center-width,center+width):
            if not math.isnan( msg.ranges[i] ) and not math.isinf( msg.ranges[i] ):
               if msg.ranges[i]<self.tooClose and msg.ranges[i]>0.0:
                   if i<center:
                      #print("L bump")
                      self.bumpLeft=True 
                      if i>(center-frontZone):
                          self.bumpFront=True
                          #print("Bump Front/L")
                   else:
                       #print("R bump")
                       self.bumpRight=True
                       if i<(center+frontZone):
                          self.bumpFront=True
                          #print("Bump Front/R")
        return

    #
    # callback for the PTU unit for PR robot
    # will do image capture if flag is set
    # this version handles combined angle of robot
    # and PT unit
    
    def ptuCallback(self,data):
        #print("PTU callback")
        PTU = data.position
        temp_pan = math.degrees(PTU[0])
        temp_tilt = math.degrees(PTU[1])
        self.ptu=(temp_pan,temp_tilt)
        accuracy = 0.3
        
        current_angle = math.degrees(self.Pose[2])
        combined_angle = current_angle + temp_pan
        
        if combined_angle > 180:
            combined_angle = combined_angle - 360
        if combined_angle < -180:
            combined_angle = combined_angle + 360     
        #print(combined_angle)
        
        if self.ptuCapture:
            #print("expecting capture")
            count = 0
            for a in self.lookaround_angles:
                if abs(a - combined_angle) < accuracy:
                    count += 1
                    index = self.lookaround_angles.index(a) 
                    self.panImageList[index]=self.cameraImage
                    #self.panDepthImageList[index] = self.cropped_depth_image
                    self.panDepthImageList[index] = self.depthImage
                    #cv2.imwrite("PIO"+str(index)+".jpg",self.cameraImage)
                    print("PTU image capture: angle=",combined_angle," target=",a,
                           "index=",self.lookaround_angles.index(a), "ctr=", count)
                    if count == 6: # got all
                        self.ptuCapture=False
                        print("PTU image capture: Done.")
                  
        #if gCtr > 40 and not gWait: # output the PTU position every few secs
        #print("PT position [pan,tilt]:",temp_pan,temp_tilt)
        #gCtr = 0
        return
    ''' old version
    def ptuCallback(self,data):
        #print("PTU callback")
        PTU = data.position
        temp_pan = math.degrees(PTU[0])
        temp_tilt = math.degrees(PTU[1])
        self.ptu=(temp_pan,temp_tilt)
        accuracy = 0.3
        if self.ptuCapture:
            #print("expecting capture")
            for a in self.lookaround_angles:
                if a+accuracy>=temp_pan and a-accuracy<=temp_pan:
                    index=self.lookaround_angles.index(a) 
                    self.panImageList[index]=self.cameraImage
                    #cv2.imwrite("PIO"+str(index)+".jpg",self.cameraImage)
                    print("PTU image capture: angle=",temp_pan," target=",a,
                           "index=",self.lookaround_angles.index(a))
                    if index==0: # got all
                        self.ptuCapture=False
                        print("PTU image capture: Done.")

        #if gCtr > 40 and not gWait: # output the PTU position every few secs
        #print("PT position [pan,tilt]:",temp_pan,temp_tilt)
        #gCtr = 0
        return
        '''

    # send a PTU command to a PR robot
    
    def sendPTcommand(self,p,t,seq,vel=0.1):
        #print("Starting PT")
        msg = JointState()
        msg.header.frame_id='0'
        msg.header.stamp = rospy.Time.now()
        msg.name=["pan","tilt"]
        msg.position = [p,np.radians(self.default_tilt)]
        msg.velocity=[vel,vel]
        msg.effort=[1,1]
        #print("Send PTU msg ")
        self.ptu_pub.publish(msg)
        #print("Sent")
        return seq+1
        
        
    # use the PTU to get a panoramic image list
    #  scans from -120 to +180 setting capture flag
    # image capture is done in the ptu callback
    #
    def getPTUPanorama(self):
        msg_seq_num=0
        '''
        print("getPTUPanorama: started, moving to 0")
        
        msg_seq_num = self.sendPTcommand(0,0,msg_seq_num)
        while self.ptu[0]!=0:
            rospy.sleep(1)
        print("getPTUPanorama: Camera at 0, pan=",self.ptu[0])
        rospy.sleep(1)
        '''
        print("getPTUPanorama: moving to 180")
        tilt = 0 # -20
        msg_seq_num = self.sendPTcommand(math.radians(181.0),math.radians(tilt),msg_seq_num,vel=0.5)
        while self.ptu[0]<= 180.5:
            rospy.sleep(1)
        print("getPTUPanorama: Camera at 180, pan=",self.ptu[0])
        
        print("getPTUPanorama: moving to -120")
        self.ptuCapture=True # starts a capture
        msg_seq_num = self.sendPTcommand(math.radians(-122.0),math.radians(tilt),msg_seq_num)
        while self.ptu[0]>= -121.5:
            rospy.sleep(1)
        print("getPTUPanorama: Camera at -120, pan=",self.ptu[0])
  
        
        self.ptuCapture=False # just in case, but it should be false anyway
        
        msg_seq_num = self.sendPTcommand(math.radians(0.0),math.radians(tilt),msg_seq_num,vel=0.5)
        print("getPTUPanorama:Asynch reset to 0 sent, ending.")
        #msg_seq_num = self.sendPTcommand(0,0,msg_seq_num)
        #while self.ptu[0]<0:
        #    rospy.sleep(1)
        #print("getPTUPanorama: Camera back at origin, Done.",self.ptu[0])
        return


    #Move the robot to position x,y using odometry
    def goto(self,x,y):
        #
        threshold = 1.0
        rate = rospy.Rate(20)
        lgain = 0.3
        again = 2.0 
        while not rospy.is_shutdown() and np.hypot(x-self.Pose[0],y-self.Pose[1])>threshold:
            delTheta = math.atan2(y-self.Pose[1], x-self.Pose[0]) - self.Pose[2]
            # check for angle 'wrapping around'
            if delTheta<-math.pi:
                delTheta += 2*math.pi
            elif delTheta>math.pi:
                delTheta -= 2*math.pi
            #print delTheta, self.Pose[2]
            delDist = np.hypot(x-self.Pose[0],y-self.Pose[1])
            self.setVel( lgain*delDist, again*delTheta)
            rate.sleep()
        print  ("Move ",self.modelName," Done ","e=",round(np.hypot(x-self.Pose[0],y-self.Pose[1]),2))
        print  ("Loc= (",round(self.Pose[0],2), round(self.Pose[1],2),")") 
        self.setVel(0.0,0.0)
        return   
        
    # use the bump sensors to decide on a frward, turn or backup if necessary
    # returns recommended turnvel and linear vel
    # input is recommended max forward velocity
    # bump left means turn left to avoid bump
    def avoidObstacleVel(self,vel):
        tv,lv=0.0,0.0
        flip = 1.0 # to invert OA behavior
        if self.simFlag:
            tvgain = 0.6
            lvdiv = 4
        else:
            tvgain = 0.6
            lvdiv=8
        if self.bumpFront or (self.bumpLeft and self.bumpRight):
            #print("BF!")
            tv=0.0
            lv=-vel
        if self.bumpLeft:
            #print("BL")
            tv=tvgain*flip
            lv=vel/lvdiv
        elif self.bumpRight:
            #print("BR")
            tv =-tvgain*flip
            lv=vel/lvdiv
        else:
            tv=0.0
            lv=vel

        return tv,lv
 
    
    # Move a distance d, start straight but react to obstacles by turning
    # and return the track
    def zip(self,d):
        #
        track=[]
        if self.debug_homingwindow:
            display = 'Navigating '+self.modelName
            cv2.namedWindow(display, cv2.WINDOW_AUTOSIZE)
        print("Zipping {}".format(d),end=" ")
        threshold = 1.00
        rate = rospy.Rate(20)
        vel = 0.4
        start=list(self.Pose)
        dist=0
        while not rospy.is_shutdown() and dist<d:
            tv,lv=self.avoidObstacleVel(vel)   
            self.setVel(lv,tv)
            rate.sleep()
            dist=np.hypot(start[0]-self.Pose[0],start[1]-self.Pose[1])
            track.append((self.modelName[-1],self.Pose[0],self.Pose[1]))#robot id added
            #print(self.bumpLeft,self.bumpRight," d={:2.2}".format(dist))
            if self.debug_homingwindow:
                cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                cv2.waitKey(10) # HAVE to do this for image to show in the window
        print(" Zipped")
        self.setVel(0.0,0.0)
        return track
    
    # Move forward until within a distance d of some surface, left,right or front  
    def approach(self,d):
        #
        track=[]
        if self.debug_homingwindow:
            display = 'Approaching '+self.modelName
            cv2.namedWindow(display, cv2.WINDOW_AUTOSIZE)
        print("Approaching to within {}".format(d),end=" ")
        rate = rospy.Rate(10)
        vel = 0.5
        stored = self.tooClose
        self.tooClose = d
        while not rospy.is_shutdown() and not (self.bumpFront or self.bumpLeft or self.bumpRight):
            tv,lv=self.avoidObstacleVel(vel) 
            print("A: lv={:2} tv={:2}".format(lv,tv))
            self.setVel(lv,tv)
            track.append((self.modelName[-1],self.Pose[0],self.Pose[1]))#robot id added
            rate.sleep()
            #print(self.bumpLeft,self.bumpRight)
            if self.debug_homingwindow:
                cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                cv2.waitKey(10) # HAVE to do this for image to show in the window
        print(" Approached")
        self.setVel(0.0,0.0)
        self.tooClose=stored
        return  track
        
    # Use semaphore to get access to YOLO and return n top detections
    def safeYolo(self,sem,n):
        if not sem is None:
            sem.acquire()
        self.yolo.doYolo(self.cameraImage,doBlur=True)
        toplist=self.yolo.topDetection(n)
        if not sem is None:
            sem.release()
        return toplist
        
    # Move a distance d, start straight but react to obstacles by turning
    # use camera to center/recenter on home each time
    def zipHome(self,tscale,offsetfn=None,pausefn=None,sem=None):
        #
        savethresh = self.yolo.thresh
        self.yolo.thresh=0.05
        track=[]
        flip=1.0
        if self.debug_homingwindow:
            display = 'Navigating '+self.modelName
            cv2.namedWindow(display, cv2.WINDOW_AUTOSIZE)
        print("HomeZipping target scale:{}".format(tscale))
        threshold = 1.0
        rate = rospy.Rate(10)
        if self.simFlag:
            velmax=0.9
            angGain = 0.001 # simulation
        else:
            velmax=0.2
            angGain = 0.008
        start=list(self.Pose)
        dist=0
        #frontIndex=2
        deadRegion=10 # dead region for error +/- this
        h,w,_=self.cameraImage.shape # image dim
        
        # Try to find the target to home to
        maxTries=10 # how many looks for target
        ctr=0
        while ctr<maxTries: # try several times
            toplist=self.safeYolo(sem,1) # get best 1 detection
            if len(toplist)>0:
                break # got one
            ctr += 1
        if ctr>=maxTries: # give up if nothing in maxTries
            print("zipHome: no target in view!")
            if self.debug_homingwindow:
                cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                cv2.waitKey(0) # HAVE to do this for image to show in the window
            return False,track
            
        print("zipHome: Target acquired")    
        plv,ptv,psc,lv,tv,scale=0.0,0.0,0.0,0.0,0.0,0.0
        targetClass = toplist[0][0]
        bb = toplist[0][2]
        targetScale = scale = psc = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w) 
        print("Ziphome target class: ",targetClass," at least scale ",targetScale)
        
        ctr=0 # to control amount of ouput
        while not rospy.is_shutdown() and scale<tscale: #0.35:
            # check for visual home target
            toplist=self.safeYolo(sem,10) # best 10 detections

            #print("Top list ",toplist[0][2])
            if len(toplist)==0:
                print("zipHome: No yolo object in view, waiting\n")
                vel=0.05
                tv,lv=self.avoidObstacleVel(vel)
                self.setVel(lv,tv)
                rate.sleep()
                continue
            for i in range(len(toplist)):
                if toplist[i][0]==targetClass:
                    bb = toplist[i][2]
                    mid = (bb[0]+bb[2])/2
                    s = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w) # candidate scale
                    #print("** Scale=",scale," psc=",psc,abs(scale-psc))
                    if abs(s-psc)<0.1: #0.05:
                       break # assume highest prob class instance with same scale is our target
                       
            if not toplist[i][0]==targetClass and abs(scale-psc)<0.1:#0.05:
                print("zipHome: No yolo *home* object in view, waiting ",toplist)
                vel=0.05
                tv,lv=self.avoidObstacleVel(vel)
                self.setVel(lv,tv)
                rate.sleep()
                continue

            # calculate the scale for this object
            seenClass = toplist[i][0]
            #bb = toplist[i][2]
            #mid = (bb[0]+bb[2])/2
            #scale = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w) 
           
            offset=0
            if not offsetfn is None:
                offset = offsetfn(scale)
            error = (w/2 - mid + offset)
            
            vel = velmax - scale
            #override velocity if there is an immediate obstacle
            tv,lv=self.avoidObstacleVel(vel)

            if seenClass!=targetClass or s<targetScale*0.9:
                print("zipHome: Target,scale is",targetClass,targetScale," but saw:",seenClass,scale," searching ...")
                if random.randint(0,100) < 10:
                    flip = -flip*1.1
                lv,tv=min(0.4,plv),0.1*flip # continue in old direction but turn a little
                
                self.setVel(lv,tv)
                rate.sleep()
            else: # this is the actual servoing behavior
                scale = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w) 
                # set velocity to center the home target
                if error<deadRegion and tv==0.0:
                    tv = error*angGain # 0.1
                elif error>deadRegion and tv==0.0:
                    tv = error*angGain #-0.1
                if not pausefn is None and pausefn(scale):
                    lv,tv=0.0,0.0
                #send velocities           
                self.setVel(min(lv,0.5),tv)
                rate.sleep()
            ptv,plv,psc=tv,lv,scale # remember last velocities and scale
            dist=np.hypot(start[0]-self.Pose[0],start[1]-self.Pose[1])
            track.append((self.modelName[-1],self.Pose[0],self.Pose[1]))#robot id added
            ctr+=1
            if ctr % 1 ==0 :
                print(self.modelName,": Er={} Sc={:2.2} lv={:2.2} tv={:2.2} off={}".format(error,scale,lv,tv,offset))
            #print(self.bumpLeft,self.bumpRight," d={:2.2}".format(dist))
            if self.debug_homingwindow:
                cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                cv2.waitKey(10) # HAVE to do this for image to show in the window
        print(" HomeZipped.")
        self.setVel(0.0,0.0)
        self.yolo.thresh= savethresh 
        return True,track
            
    #Spin the robot to an absolute pose (in world angles) RADIANS
    def spin(self,target_angle):
        def wrap(angle):
            # wrap target first
            if angle<-math.pi:
                    angle += 2*math.pi
            elif angle>math.pi:
                    angle -= 2*math.pi
            return angle
        if self.rFlag: # real robot but won't be moved
            rospy.sleep(0.5)
            return
        target_angle=wrap(target_angle)
        self.Pose[2]=wrap(self.Pose[2])
              
        accuracy = 0.05 # radians
        adist = abs(self.Pose[2]-target_angle)
        vgain=  1 #Originally 1 #1.25
        direction2go = 1
        if target_angle<self.Pose[2]: # turn +ve/CCW or -ve/CW
            direction2go = -1 
        
        #print ("Spinning to rad=",target_angle, " from rad=",self.Pose[2]," vgain= ",vgain)
        rate=rospy.Rate(20)
        while not rospy.is_shutdown() and adist>accuracy:
            adist = abs(self.Pose[2]-target_angle)
            self.setVel(0.0,direction2go*vgain*adist)
            rate.sleep()

        #print ("Spin ",self.modelName," complete at radians=",
        #       self.Pose[2]," in degrees=",math.degrees(self.Pose[2]))
        self.setVel(0.0,0.0)
        return

    #----------------------------------------------------------------------------

    
    # Carry out feature detector  processing on an image
    # called sift, but does other feature detectors
    
    def siftImage(self,image,mask=None,verbose=False):
        # calculate average color
        
        channels = [ mask, mask, mask ]
        m = cv2.merge(channels) # super inefficient
        #print("Merged image ",image.shape, m.shape)
        roi = cv2.multiply(image,m)
        avgColorSum = cv2.sumElems(roi)
        avgMaskSum = cv2.sumElems(mask)
        #print("Pixel sums ",avgColorSum, avgMaskSum)
        avgColor = [c/avgMaskSum[0] for c in avgColorSum]
        #print("Avg color ",avgColor)
        #ch=input("Continue?")
        # calculate features
        
        gray_image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        bl_image = cv2.blur(gray_image,(3,3))
        eq_image = cv2.equalizeHist(bl_image)

        #print("Going into feature detector using ",self.usedetector)
        if self.usedetector=="SIFT":
            features, descriptor = self.sift.detectAndCompute(bl_image,mask)
        elif self.usedetector=="ORB":
            features, descriptor = self.orb.detectAndCompute(bl_image,mask)
        elif self.usedetector=="SURF":
            features, descriptor = self.surf.detectAndCompute(bl_image,mask)
        elif self.usedetector=="SPSG":
            features,descriptor=[cv2.KeyPoint(0,0,0)],[]
        else:
            print("MALV2: featuredetector type not set")
            exit() 
        if verbose:
            print("Features: #features=",len(features)," size=",sys.getsizeof(features))
        return features,descriptor, avgColor
        
    # Convert image x coordinates to angles based on camera FOV
    def convertKPangle(self, keypoints, image_height=None, image_width=None):
        """
        converts keypoint angles to simulate a panorama.
        """
        # shape is h,w,c
        if image_height is None:
            image_width = self.cameraImage.shape[1]
            image_height = self.cameraImage.shape[0]

        keypoints_copy = keypoints[:]
        FOV = 62.2 # raspberry camera pi camera V2 f=3.04mm
        if self.modelName[0:2]=='PR':
            FOV = 86 # intel realsense D435
        
        for i, kp in enumerate(keypoints_copy):
            # determine which quarter each point falls within
            position = kp.pt[0]
            angle = -(position - image_width/2) * (FOV/image_width)
            kp.angle = angle

        return keypoints_copy
        
    # return the smallest angle to turn - degrees
    def efficientAngle(self, turn_angle):
        if turn_angle > 360 or turn_angle < -360:
            sign = turn_angle/abs(turn_angle)
            mod_turn = turn_angle%360
            turn_angle = sign * mod_turn
        if turn_angle > 180:
            shift_turn = turn_angle - 360
        elif turn_angle < -180:
            shift_turn = turn_angle + 360
        else:
            shift_turn = turn_angle
        return shift_turn


                    
                

    #Carry out feature processing to make ALV home or ALV current images
    # setHome to force this to be the home image
    # fakeHome to provide an image othr than the camera to be used for home
    # called SIFT, but uses other feature detectors

    def SIFT_ALV(self, draw=False, setHome=False, similarityRatio=.75, instant=False, 
                        resize=True, fakeHome=None, fakeDepth=None, method=1,selfindex=None, verbose=False,
                        newYoloThreshold=-1):
        # returns the average depth in a small window around x,y
        def averageDepth(image,x,y):
            if image is None:
                return 0
            d=image[int(y)][int(x)]
            #print(x,y)
            #print(d)
            #print("")
            if not np.isnan(d) and not np.isinf(d) and d>0:
                return d
            return 0
            '''
            h,w = image.shape
            #print(h,x,y)
            s,c=0,0
            for u in [1,0,-1]:
                for v in [1,0,-1]:
                    uu,vv=int(x+u),int(y+v)
                    if uu in range(0,w) and vv in range(0,h):
                        d = image[vv][uu]
                        if not  np.isnan(d) and not np.isinf(d) and d>0:
                            s,c=s+d,c+1
            #print(s,c)
            if c>0:
                return float(s)/float(c)
            return 0.0
            '''
        # SIFT_ALV function starts here
        # Support homing for an image other than the camera
        if fakeHome is None:
            panorama = self.cameraImage
            depthPanorama = self.depthImage # this will be different for real robot!
            #print("SIFT_ALV: Using camera image")
        else:
            panorama = fakeHome
            depthPanorama = fakeDepth
            #print("WARNING!! fake home needs extension for depth!")
            
        hh,hw=panorama.shape[0],panorama.shape[1]
        # calculate SIFT/SURF/ORB features
        # no mask
        #features, descriptor = self.siftImage(panorama)
        if selfindex==None:
            #print("SIFT_ALV: calculating new SIFT")
            sList,dList,mList = self.processCamera(panorama,method=method,debug=verbose,
                                                    newYoloThreshold=newYoloThreshold)
            features,descriptor,color=sList[0]
            self.lastmethod = method
        else:
            #print("SIFT_ALV: using existing sift index=",selfindex)
            features,descriptor,color=self.panosift[selfindex] # don't need to reprocess
        
        self.goodness=1000
        
        if len(features) < 1:
            print("SIFT_ALV: No SIFT/SURF/ORB Features detected in current image")
            return False
        
        # store the raw data from the feature processing
        if setHome: # Store the home features and descriptor for finding matches later
            self._home_sift_tuple = [features, descriptor]
            self._home_image = panorama
            self._home_depth = depthPanorama
            self._home_position = self.Pose[0:2] # to calc performance error only
            self. feature_blocked=[] # no feature blocked at first
            self.learn_blocked=False # and disallow changing the list
            self.home_yoloclass = self.last_yoloclass
            self.home_yoloscale = 1.1*self.last_yoloscale
            depth_home_features = [ averageDepth(self._home_depth,f.pt[1],f.pt[0])  for f in features ]
            #print("SIFT_ALV: Setting Home Information")
            
        else: # For a homing step, match this SIFt to home image
            self._curr_sift_tuple = [features, descriptor]
            self._curr_image = panorama
            self._curr_depth = depthPanorama
            
            #check sizes!
            hh,hw,hc = self._home_image.shape
            ch,cw,cc = self._curr_image.shape
            
            if (hh!=ch) or (hw!=cw) or (hc!=cc):
                print("SIFT_ALV: ERROR! Home & Current different shape! ",[hh,hw,hc],[ch,cw,cc])

            # Using a brute force matcher to match to Home. If this becomes a problem, 
            #  we can switch to FLANN fairly easily           

            if self.usedetector=="SIFT":
                bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            elif self.usedetector=="ORB":
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            elif self.usedetector=="SURF":
                bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            elif self.usedetector=="SPSG":
                #print("using SPSG")
                bf = self.spsg_matching
            else:
                print("SIFT_ALV: feature detector is not set")
                exit()
                
            if self.usedetector=="SPSG":
                #
                inp0 = frame2tensor(cv2.cvtColor(self._home_image,cv2.COLOR_BGR2GRAY),self.spsg_device)
                inp1 = frame2tensor(cv2.cvtColor(panorama,cv2.COLOR_BGR2GRAY),self.spsg_device)
                #cv2.imshow("home image "+self.modelName, cv2.resize(self._home_image,(320,240)))
                #cv2.waitKey(0)
                #cv2.imshow("panorama "+self.modelName, cv2.resize(panorama,(320,240)))
                #cv2.waitKey(0) # pause
                #cv2.imwrite("dbg_home.jpg",self._home_image)
                #cv2.imwrite("dbg_current.jpg",panorama)
                pred = bf({'image0': inp0, 'image1': inp1})
                pred = {k: v[0].cpu().numpy() for k, v in pred.items()}
                kpts0, kpts1 = pred['keypoints0'], pred['keypoints1']
                matches, conf = pred['matches0'], pred['matching_scores0']
                # Keep the matching keypoints.
                valid = matches > -1
                mkpts0 = kpts0[valid]
                mkpts1 = kpts1[matches[valid]]
                #print('mkpt0 ',mkpts0[0])
                mconf = conf[valid]
                sc=0.0
                if len(mconf)>0:
                    sc = mconf.sum()/len(mconf)
                #print("SPSG Confid: ",sc," len ",len(mconf))
                self.goodness = 100*(1.0-sc) #change from confidence to distance goodness
                matching_features = [ ] #cv2.KeyPoint(float(f[0]),float(f[1]),0 ) for f in mkpts1 ]
                depth_matching_features = [ ] #averageDepth(self._curr_depth,f[1],f[0]) for f in mkpts1]
                home_features = [ ] #cv2.KeyPoint(float(f[0]),float(f[1]),0) for f in mkpts0 ]
                depth_home_features = [ ] #averageDepth(self._home_depth,f[1],f[0])  for f in mkpts0 ]
                dropped=0
                for (f1,f0) in zip(mkpts1,mkpts0):
                    d1 = averageDepth(self._curr_depth,f1[0],f1[1])
                    d0 = averageDepth(self._home_depth,f0[0],f0[1])
                    if d1==0 or d0==0:
                        dropped+=1
                        continue # 10/25/25 Had commented this statement out for intel realsense homing to work
                                 # however, it causes premature homing end for distant simulation runs, so 
                                 # put it back in. Probably was not good for intel realse either
                    matching_features.append( cv2.KeyPoint(float(f1[0]),float(f1[1]),0 ) )
                    depth_matching_features.append(d1)
                    home_features.append(cv2.KeyPoint(float(f0[0]),float(f0[1]),0))
                    depth_home_features.append(d0)
                print("SPSG |homef|=",len(home_features)," |feat|=",len(matching_features)," dropped ",dropped)
                if len(home_features)<10:
                    print("SPSG: too few home features")
                    return False
                
                
            else: #SIFT/SURF/ORB matching
                home_descriptor = self._home_sift_tuple[1]
                # brute force matching of descriptors from home and current image
                #matches = bf.knnMatch(home_descriptor, descriptor, k=2)
                matches = bf.match(home_descriptor, descriptor)
            
                similarityRatio=self.sift_similarity # for matches
                minMatches = self.sift_minmatches # at least this number necc for ransac
                ransacError = self.sift_rerror # range 1 to 10

                # next filter the matches to just the good matches
                bestmatch = [] # matched feature
                homematch = [] # home feature that was matched
                bestfeaturematch=[]
                if len(features)<2 or len(matches)<minMatches:
                    print("SIFT_ALV: too few matches right at start")                  
                    return False           
                #Step 1: filter the best matches using a ratio test
                #for q,t in matches:
                for q in matches:
                    #if q.distance < similarityRatio*t.distance and not q.queryIdx in self.feature_blocked:
                    homematch.append(self._home_sift_tuple[0][q.queryIdx])
                    bestmatch.append(q)
                    bestfeaturematch.append(features[q.trainIdx])
                if len(bestmatch)<minMatches: # too few matches after Step 1
                    print("SIFT_ALV: too few matches after filtering")                  
                    return False
           
                #Step 2: filter these best matches using RANSAC                                   
                srcpts = np.float32([self._home_sift_tuple[0][m.queryIdx].pt for m in bestmatch]).reshape(-1,2)
                dstpts = np.float32([self._curr_sift_tuple[0][m.trainIdx].pt for m in bestmatch]).reshape(-1,2)
                H, mask = cv2.findHomography(srcpts,dstpts, cv2.RANSAC, ransacError)
       
                # calculate the number, goodness av X,Y coordinate & BB for these inlier matches
                ml = 0
                goodness=0.0
                qx,tx=0.0,0.0
                qy,ty=0.0,0.0
                # BB range for the mapping
                minqx,maxqx,mintx,maxtx=10000,0,10000,0
                minqy,maxqy,minty,maxty=10000,0,10000,0
                matching_features,depth_matching_features = [],[] # final list of matching features
                home_features,depth_home_features = [],[] # final list of home features matched 
                for k in range( len(srcpts) ):
                    if mask[k]:
                        qx += srcpts[k][0]
                        tx += dstpts[k][0]
                        minqx,maxqx=testRange(minqx,maxqx,srcpts[k][0])
                        mintx,maxtx=testRange(mintx,maxtx,dstpts[k][0])
                        minqy,maxqy=testRange(minqy,maxqy,srcpts[k][1])
                        minty,maxty=testRange(minty,maxty,dstpts[k][1])
                        goodness += bestmatch[k].distance
                        matching_features.append( bestfeaturematch[k] )
                        x,y=bestfeaturematch[k].pt
                        depth_matching_features.append( averageDepth(self._curr_depth,x,y) )
                        x,y=homematch[k].pt
                        home_features.append( homematch[k] )
                        depth_home_features.append( averageDepth(self._home_depth,x,y) )
                self.inliers=minMatches
                if len(matching_features)<minMatches/2: # too few matches                    
                    print("SIFT_ALV: Too few matches after RANSAC.")
                    return False

                nzlength = max(len(matching_features),1) # should never happen due to minMatches filter
                if verbose:
                    print("SIFT_ALV: #matches=",len(matching_features)," goodness=",round(goodness/nzlength,2))
                self.goodness = round(goodness/nzlength,2)
            
                if draw: # show an image of the matching between home and current
                    #print("home image:",self._home_image.shape," ; current image:",self._curr_image.shape)
                    img = cv2.drawMatches(self._home_image,self._home_sift_tuple[0],self._curr_image,
                                       self._curr_sift_tuple[0],matches1to2=bestmatch,
                                       matchesMask=mask.ravel().tolist(),outImg=None,flags=2)
                    cv2.imshow("Matches:"+self.modelName, cv2.resize(img,(2*320,240)))
                    if not self.debug_homingwindow:
                        cv2.waitKey(0) # pause
                    else:
                        cv2.waitKey(1) # don't pause, this is 'alternate' homing window that shows matches
            #END of SIFT/SURF/ORB matching

        # convert angles to expected angles
        if setHome:
            features = self.convertKPangle(features,hh,hw)
            match = [features]
            depth_match = [depth_home_features]
        else:
            features = self.convertKPangle(matching_features,hh,hw)
            home_matches = self.convertKPangle(home_features,hh,hw)
            match = [home_matches, features]
            depth_match=[depth_home_features, depth_matching_features]
            #print("depth match ",depth_match)
        home_match = True
        for i,feats in enumerate(match):
            dataframe_list = []
            for j,feature in enumerate(feats):
                #start with 'feature' label, to be consitent with landmark_ALV
                dataframe_row = [0] # ['feature']
                # append bearing, bearing wrt. home
                bearing = feature.angle
                #bearing_wrt_home = self.efficientAngle(bearing - (self._homing_angle - self._relative_angle))
                dataframe_row += [bearing] #, bearing_wrt_home]
                # add image x,y and depth
                x,y=feature.pt
                z= np.float64( depth_match[i][j] )
                dataframe_row += [x,y,z]
                #print(f'{i},{j}: {x} {y} {z}')

                # we can't know the true x,y, or distance, so append zeros
                #dataframe_row += [0, 0, 0]
                # append x,y unit position, because of how I have the relative x-axis set up, need to negate the unit_x
                #unit_x = math.sin(math.radians(bearing))
                #unit_y = math.cos(math.radians(bearing))
                #dataframe_row += [unit_x, unit_y]
                # cannot know x_wrt_home, or y_wrt_home, but zeros to keep consistent format with landmark_ALV
                #dataframe_row += [0, 0]
                # append x,y unit position wrt. home, because of how I have the relative x-axis set up, need to negate the unit_x
                #unit_x_wrt_home = math.sin(math.radians(bearing_wrt_home))
                #unit_y_wrt_home = math.cos(math.radians(bearing_wrt_home))
                #dataframe_row += [unit_x_wrt_home, unit_y_wrt_home]
                dataframe_row += [feature.pt[1]] # y position
                # add row to dataframe list
                dataframe_list.append(dataframe_row)
            col_names = ['label', 'bearing', 'x','y','depth', 'image_y']
            #col_names = ['label', 'bearing', 'bearing_wrt_home', 'x', 'y', 'depth', 'unit_x',
            #             'unit_y', 'x_wrt_home', 'y_wrt_home', 'unit_x_wrt_home', 'unit_y_wrt_home','image_y']
            # Return as a pandas dataframe
            df = pd.DataFrame(dataframe_list, columns=col_names)
            # this only activates when home is set
            if setHome : #and home_match:
                self._full_homingALV = df
                #print("SIFT_ALV: full homing reset")
            # both of below activate each time for homing comparison
            if home_match:
                self._homingALV = df
                #print("SIFT_ALV:  homing reset")
            else:
                self._currentALV = df
                #print("SIFT_ALV: current reset")
            home_match = False
        return True


    
    # calculate the return to home data from the home and current SIFT ALV data
    #def getReturnALV(self, thresh=.3, draw=False, unit=True, SIFT=True, similarityRatio=.75, full=False, instant=True):
    def getReturnALV(self,draw=False, full=False, method=1, newYoloThreshold=-1):
        #print("Calling get return ALV")
        assert self._homingALV is not None, "Error: Must Set Homing ALV first."
        anyFeatures = self.SIFT_ALV(setHome=False,method=method,draw=False,newYoloThreshold=newYoloThreshold)
        if len(self._currentALV)==0 or not anyFeatures or self.goodness>200:
            print("getReturnALV: Nothing in view? ",anyFeatures, len(self._currentALV)," g=",self.goodness)
            return None,False
        if full:
            homingALV = self._full_homingALV.mean()
        homingALV = self._homingALV.mean()
        currentALV = self._currentALV.mean()
        print("homing: ",homingALV.depth," current: ",currentALV.depth)
        returnALV = currentALV - homingALV
        #print("returnALV: fALV.b={:.2f} hALV.b={:.2f} cALV.b={:.2f}".format(
        #    self._full_homingALV.mean().bearing,homingALV.bearing,currentALV.bearing))
        return returnALV, True
    
    
    # simplified member function to set home view
    def setHome(self,tempHome=None,tempDepth=None,threshold=0,method=1):
        '''make whatever is in view or temphome now the home view'''
        
        self.homeThreshold = self.defaultHome
        if threshold!=0: 
            self.homeThreshold=threshold # threshold for this home
            
        #
        ret =  self.SIFT_ALV(setHome=True,fakeHome=tempHome,fakeDepth=tempDepth,method=method)
        #print("SetHome: full",self._full_homingALV.mean().bearing)
        #print("SetHome: home",self._homingALV.mean().bearing," methd=",self.lastmethod,self.home_yoloclass)
        return ret
        
        
    # simplified member function to compare stored image to prior stored home
    # check return True/false for whether there was any match, and self.goodness for quality
    # the homing vector is also available if needed
    def compareHome(self,tempHome=None,panindex=None):
        '''compare whatever is in view or temphome to the home view'''
        ret = self.SIFT_ALV(setHome=False,fakeHome=tempHome,selfindex=panindex,draw=False)
        lastClass = self.last_yoloclass
        if self.lastmethod==1:
            if panindex!=None:
                lastClass = self.panodet[panindex][0]
            # print("compareHome: ",self.lastmethod,lastClass, self.home_yoloclass,self.goodness)
            if lastClass != self.home_yoloclass:
                self.goodness=1000 # no match
        return ret
    
      # Use semaphore to get access to SIFT
    def safeReturnALV(self,sem,method,newYoloThreshold=-1):
        if not sem is None:
            sem.acquire()
        ret,inView = self.getReturnALV(method=method,newYoloThreshold=newYoloThreshold) # get home vector
        if not sem is None:
            sem.release()
        return ret,inView

    # try to reidentify home by just wobbling a little
    # give up after doing this a few times
    def relocateHome(self,prevbearing,display):
        if self.homeWobbleCount>50:
            return True
        if not prevbearing is None:
            self.setVel(0.01,-prevbearing)
        else:
            self.setVel(0.01,0.1)
        #self.homeWobble = - self.homeWobble
        if self.debug_homingwindow:
            cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
            ret=cv2.waitKey(1) # HAVE to do this for image to show in the window
        return False
        

    #
    # revised depth homing -- TESTING
    #
    #   
    # function to go back to a previously defined home view
    def goHome(self,offsetB=0,offsetY=0,sem=None,method=0,ds=False): #holoF is forced hilo
        # pick motion thresholds and gains approporiate for the robot model
        def selectGains(name):
            if name[0:2]=="PR": # physical pioneer
                bg,dg=0.01,0.0001
                bt,dt=1.0,50
            elif name[0:2]=="TR": # physical turtlebot
                bg,dg=0.25,0.06
                bt,dt=0.1,1
            else: # simulated robot
                bg,dg=0.25,0.06
                bt,dt=0.1,1
            return bg,dg,bt,dt
        #
        def filter(current,prev):
            if prev is None:
                return current
            return 0.6*current + 0.3*prev
        #
        # start of goHome() function
        dbg_ctr,dbg_max=0,10
        display=''
        if self.debug_homingwindow:
            display = 'Dept Homing '+self.modelName
            cv2.namedWindow(display+"RGB", cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow(display+"Dpth", cv2.WINDOW_AUTOSIZE)
        self.setVel(0.0,0.0)
        rate = rospy.Rate(10)
        #
        track = []       #store homing track
        maxSteps=1000    # max number steps as timeout
        numSteps=0       # counter for num steps
        # Get the camera dimension, safely
        if not self.rFlag:
            h,w=self.cameraImage.shape[0],self.cameraImage.shape[1] # image dim
        else:
            h,w=self.panocam[0].shape[0],self.panocam[0].shape[1]
        if self.modelName[0:1]=='PR':
           print("Homing: centering the physical camera for pioneer model")
           self.sendPTcommand(0,0,1) # center the camera
        elif self.modelName[0]=='P': # simulated pioneer
           print("Homing: centering simulated camera for pioneer model")
           self.spinLinkState( self.loadModelState()) #  center the camera
        # start message
        print("Depth goHome: ",self.modelName," methd ",method," offsts ",
               offsetB,offsetY," starting..")
        # homing constants
        endHoming=False  # general flag to stop homing for any reason
        self.homeWobbleCount=0 # used in relocate target
        panratio=0.9 # how much pan versus robot to turn
        firstE=None
        # select gains and thresholds for this model robot
        bearingGain,depthGain,bearingT,depthT=selectGains(self.modelName)
        print("GAINS: ",bearingGain,depthGain,bearingT,depthT)
        # initialize the measurement variables
        depth,bearing,prevdepth,prevbearing=0.0,0.0,None,None
        # Start homing loop!
        while not rospy.is_shutdown() and not endHoming:
          # add the location to the track for logging pruposes

          track.append((self.modelName[-1],self.Pose[0],self.Pose[1]))#robot id added
          # get the home vector
          ret,inView = self.safeReturnALV(sem,method=method) # get home vector
          if not inView: # home is not in view, try to find it
              endHoming=self.relocateHome(prevbearing,display)
              rate.sleep()
              continue # allow error termination
          
          # initialize the angular and linear velicities
          angvel,linvel=0.0,0.0
          # filter the offsetted measurement (from the call arguments)
          depth = filter( ret.depth  + offsetY, prevdepth)
          bearing = filter( ret.bearing  + offsetB, prevbearing)
    
          if firstE is None:
              firstE = bearing
          #  linear proportional control scheme w/deadzone
          # bearing -> ang velocity
          if bearing < -bearingT:
              angvel= bearing * bearingGain * (1.0-panratio)
          elif bearing > bearingT:
              angvel= bearing * bearingGain * (1.0-panratio)
          #depth scheduled angular bias to reduce final error
          if ds:
              angvel += 0.005 * depth * firstE
          
          # depth -> linear velocity
          if depth > depthT:
              linvel = depthGain * depth
          elif depth<-depthT:
              linvel = 0.5 * depthGain * depth
          
          # PAN control: Note this is simulation only in this version
          self.loadLinkState() # just returns if not a simulation
          #print("Pan: a=",self.ptu[0]," del=",0.2*ret.bearing,end=",")
          new_pan_angle =  self.ptu[0] + 0.2*ret.bearing*panratio
          #print(" new=",new_pan_angle)
          self.spinLinkState(np.radians(new_pan_angle))  # goes to sim OR  physical

          #override velocity if there is an immediate obstacle
          '''
          tv,lv=self.avoidObstacleVel(0.2)
          if (tv!=0):
              print("goHome: ! obstacle seen during homing, avoiding")
              angvel=tv
              linevel = lv
         '''
          self.setVel(linvel,angvel)
          # uncomment for diagnostics
          if dbg_ctr>dbg_max:
              print(self.modelName,": bearing=",round(ret.bearing,3), ", DEPTH=",
                      round(ret.depth,2), #" P=",(self.Pose[0],self.Pose[1]),
                      "     #s=",numSteps,"             lv=",round(linvel,3)," tv=",round(angvel,3)) 
              dbg_ctr=0
          dbg_ctr +=1
          '''
          print(self.modelName,
                 ": b={:.2f} Y={:.2f} #s={:.2f} lv={:.2f} AVEL={:.2f} g={}".format(
                  ret.bearing,ret.depth,numSteps, linvel, angvel,self.goodness))
          '''
          if numSteps>maxSteps or (angvel<0.001 and linvel<0.001): # termination - at home view
              self.setVel(0.0,0.0)
              home=self._home_position
              final=self.Pose[0:2]
              errorv = np.hypot(home[0]-final[0],home[1]-final[1])
              if numSteps>maxSteps:
                  errorv *= -1 # a negative error value means no convergence
              print(self.modelName," Home ",home," Final ",final," #s=(",numSteps,"/",maxSteps,") e=",
                          round(errorv,2))
              return track,errorv
          # set flag for diagnostics
          if self.debug_homingwindow:
              cv2.imshow(display+"RGB", cv2.resize(self.cameraImage,(320,240)))
              cv2.imshow(display+"Dpth", cv2.resize(self.depthImage,(320,240)))
              ret=cv2.waitKey(1) # HAVE to do this for image to show in the window
              if ret==27:
                  return track,100
          numSteps += 1
          prevbearing,prevdepth = bearing,depth # record last timestep measurements
          rate.sleep()
          # END WHILE ---------

        print("Depth goHome: Loop terminates.")
        return track,100 # ends without success

     # function to go back to a previously defined home view
    def goHomeV1(self,offsetB=0,offsetY=0,sem=None,method=1,hilo=1): #holoF is forced hilo
        def maskBB(bb,image): # make a bbox for bb in image
            color=(0,0,255)
            thickness=8  
            #left,top,right,bottom
            cv2.rectangle(image,(bb[0],bb[1]),(bb[2],bb[3]),color,thickness)
            return
            
        if self.debug_homingwindow:
            display = 'Homing '+self.modelName
            cv2.namedWindow(display, cv2.WINDOW_AUTOSIZE)
        self.setVel(0.0,0.0)
        #outf=open("yindex.csv","w")
        rate = rospy.Rate(10)
        track = []
        maxSteps=200
        numSteps=0
        nivDir=-1
        nivTime=1
        ivTime = 0
        nivInc=1
        nivCtr=0
        ivCtr=0
        maxOutView = 20 # allow a few missed views
        outViewCtr=0
        endCtr=0
        delScale=0
        
        lookAroundCtr=0
        lookAroundMax=1
        switchCtr = 0 # switch from method 1 to 0
        
        h,w=self.cameraImage.shape[0],self.cameraImage.shape[1] # image dim
        ret,inView = self.safeReturnALV(sem,method=method,newYoloThreshold=0.1)
        if method==1:
            toplist=self.yolo.topDetection(1)
            if len(toplist)==0:
                print("Homing did not have an object in view, exit")
                return None,0
            bb=toplist[0][2]
            lastGoodScale = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w)
        
        # dead zone values for bearing and image Y
        bearingT=1.0 #1.0     # threshold to terminate on bearing
        imageYT= 1.0 #5.0     # threshold to terminate on Y value
        imageST = 0.08 # threshold to terminate on scale
        midT = 20 #pixels deadzone
        print("goHomeNew: ",self.modelName," methd ",method," offsts ",
               offsetB,offsetY,"home sc=",self.home_yoloscale," hilo ",hilo," starting..")
        while not rospy.is_shutdown():
                if self.debug_homingwindow:
                    cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                    cv2.waitKey(1) # HAVE to do this for image to show in the window
  
                track.append((self.modelName[-1],self.Pose[0],self.Pose[1],time.time()))

                ret,inView = self.safeReturnALV(sem,method=method,newYoloThreshold=0.1) # get home vector
                turnvel,linvel=0.0,0.0
                #print("goHome: ",inView)
                if not inView and numSteps<maxSteps and outViewCtr<maxOutView: 
                    print("goHome: Not in view and counting ",outViewCtr,numSteps)
                    outViewCtr +=1
                    ret,inView = self.safeReturnALV(sem,method=method,newYoloThreshold=0.05) # get home vector
                    continue
                if not inView and numSteps<maxSteps and outViewCtr>=maxOutView:
                # can't see the target? Try some search pattern behavior
                    outViewCtr=0
                    print("goHome: Not in view and looking around",numSteps)
                    self.setVel(0.01,0.0)
                    #inView,a,b,c=self.turn2Home(method)
                    lookAroundCtr +=1
                    #if inView:
                    ret,inView = self.safeReturnALV(sem,method=method,newYoloThreshold=0.05) # get home vector
                if not inView or lookAroundCtr>lookAroundMax:
                    print("goHome: loss of view termination.")
                    self.setVel(0.0,0.0)
                    home=self._home_position
                    final=self.Pose[0:2]
                    error = np.hypot(home[0]-final[0],home[1]-final[1])
                    if numSteps>maxSteps:
                        error *= -1 # a negative error value means no convergence
                    status="\n"+self.modelName+" Home "+str(home)+" Final "+str(final)+" #s=("+str(numSteps)+"/"+str(maxSteps)+") e="+str(round(error,2))
                    print(status)
                    return track,error
                               
                if method==1:
                    #scale based distance servoing code
                    toplist = self.yolo.topDetection(1)
                    for i in range(len(toplist)):
                        if toplist[i][0]==self.home_yoloclass:
                            bb = toplist[i][2]
                            mid = (bb[0]+bb[2])/2
                            scale = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w) # candidate scale
                            print("** ",toplist[i][0]," Scale=",scale," lGS,diff=",lastGoodScale,abs(scale-lastGoodScale))
                            if 0<(scale-lastGoodScale)<=0.1:
                                break # assume highest prob class instance with same scale is our target
                    #
                    if not (toplist[i][0]==self.home_yoloclass) or not 0<(scale-lastGoodScale)<=0.1:
                        print("goHome: no good class OR scale target in view, switching mode...\n")
                        self.setVel(0.001,0.1)
                        switchCtr += 1
                        if switchCtr>5:
                            method=0
                            offsetY=60
                        continue
                    #
                    if self.debug_homingwindow:
                        maskBB(toplist[i][2],self.cameraImage)
                        cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                        cv2.waitKey(5) # HAVE to do this for image to show in the window
 
                    if method==1 and scale>=lastGoodScale: # ignore any method=0 scales
                        print("Scale update: lGS=",lastGoodScale," scale=",scale," method=",method)
                        lastGoodScale=scale
                    #
                    delScale = offsetY*self.home_yoloscale - scale
                    #linScale =-1.0 * ( (1.0/(offsetY*self.home_yoloscale)) - 1.0/scale)
                
                # offset the target
                ret.image_y  += offsetY
                ret.bearing += offsetB
                
                # BB control scheme
                delBearing = abs(ret.bearing-bearingT)
                delDist=abs(ret.image_y - imageYT)
                
                    
                # pick trans velocity control based on vision method
                if method==1:
                    delMid = w/2 - mid
                    if delMid > midT or delMid < -midT:
                        turnvel = delMid*0.0001
                    else:
                        turnvel=0.0
                    if delScale > imageST:
                        linvel= 3.5 * delScale #2.5*delScale
                    elif delScale < -imageST:
                        linvel= 1 * delScale # 1*delScale
                    else:
                        linevel=0.0
                else:
                    # set rotational velocity
                    if ret.bearing < -bearingT:      
                        turnvel= ret.bearing*0.06 # 0.02
                    elif ret.bearing > bearingT:
                        turnvel= ret.bearing*0.06 #0.01
                    if ret.image_y>imageYT:  
                        linvel=0.04*ret.image_y*hilo
                    elif ret.image_y<-imageYT:
                        linvel=0.015*ret.image_y*hilo
                
                #outf.write(str(self.Pose[0])+","+str(self.Pose[1])+","+str(ret.image_y)+"\n")
                #override velocity if there is an immediate obstacle
                tv,lv=self.avoidObstacleVel(0.2)
                if (tv!=0):
                    print("goHome: ! obstacle seen during homing, avoiding")
                    turnvel=tv
                    linevel = lv
                
                # velocity saturation
                if linvel>=0:
                    self.setVel(min(linvel,0.7),turnvel)
                else:
                    self.setVel(max(linvel,-0.7),turnvel)
                    
                # uncomment for diagnostics
                #print(self.modelName,": bearing=",round(ret.bearing,3), ", Y=",
                #      round(ret.image_y,2)," P=",(self.Pose[0],self.Pose[1]),
                #      " #s=",numSteps," lv=",linvel," tv=",turnvel) 
                print(self.modelName,
                 ": b={:.2f} Y={:.2f} sc={:.2f} hsc={:.2f} #s={:.2f} lv={:.2f} tv={:.2f} g={}".format(
                  ret.bearing,ret.image_y, scale, (offsetY*self.home_yoloscale),
                  numSteps, linvel, turnvel,self.goodness)) 
                  
                if (turnvel==0 and linvel==0):
                    endCtr+=1
                else:
                    endCtr=0  
                        
                if numSteps>maxSteps or (endCtr>2): # termination - at home view
                    print("goHomeNew: termination conditions met")
                    self.setVel(0.0,0.0)
                    home=self._home_position
                    final=self.Pose[0:2]
                    error = np.hypot(home[0]-final[0],home[1]-final[1])
                    if numSteps>maxSteps:
                        error *= -1 # a negative error value means no convergence
                    status="\n"+self.modelName+" Home "+str(home)+" Final "+str(final)+" #s=("+str(numSteps)+"/"+str(maxSteps)+") e="+str(round(error,2))
                    print(status)
                    return track,error
                
                numSteps += 1
                rate.sleep()
        #outf.close()
        return track,0
        
   
       
        
    # function to go back to a previously defined home view
    def goHomeV0(self,offsetB=0,offsetY=0,sem=None,method=1,hiloF=None): #holoF is forced hilo
        
        if self.debug_homingwindow:
            display = 'Homing '+self.modelName
            cv2.namedWindow(display, cv2.WINDOW_AUTOSIZE)
        self.setVel(0.0,0.0)
        rate = rospy.Rate(10)
        track = []
        maxSteps=1000
        numSteps=0
        nivDir=-1
        nivTime=2
        ivTime = 0
        nivInc=2
        nivCtr=0
        ivCtr=0
        maxOutView = 5 # allow a few missed views
        outViewCtr=0  
        
        if not self.rFlag:
            h,w=self.cameraImage.shape[0],self.cameraImage.shape[1] # image dim
        else:
            h,w=self.panocam[0].shape[0],self.panocam[0].shape[1]   
        print("goHome: ",self.modelName," methd ",method," offsts ",
               offsetB,offsetY," hilo ",hiloF," starting..")
        while not rospy.is_shutdown():
                track.append((self.modelName[-1],self.Pose[0],self.Pose[1]))#robot id added
                # dead zone values for bearing and image Y
                bearingT=1.0     # threshold to terminate on bearing
                imageYT=5.0     # threshold to terminate on Y value
                ret,inView = self.safeReturnALV(sem,method=method) # get home vector
                turnvel,linvel=0.0,0.0
                
                # can't see the target? Try some search pattern behavior
                #while not inViewgoalDestT and outViewCtr<maxOutView:
                while not inView and outViewCtr<maxOutView:
                    print("goHome: Not in view and counting")
                    ret,inView = self.safeReturnALV(sem,method=method) # get home vector
                    outViewCtr += 1
                outViewCtr=0
                if not inView: # wobble left and right to search for target
                    print("goHome: Not in view and acting")
                    self.setVel(0.0,0.2*nivDir)
                    #print(self.modelName,": home not in view, looking...")
                    # uncomment for diagnostics
                    if self.debug_homingwindow:
                        cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                        cv2.waitKey(1) # HAVE to do this for image to show in window
                    nivCtr += 1
                    ivCtr = 0
                    # increase the wobble amplitude and search range
                    if nivCtr>nivTime:
                        nivCtr=0
                        nivTime += nivInc
                        nivDir *= -1
                    numSteps += 0.2
                    if numSteps>maxSteps:
                        return track,-1
                    rate.sleep()
                    continue
                # reset any wobble search parameters
                print("goHome: target In view, acting")
                nivCtr=0
                ivCtr += 1
                if ivCtr>ivTime:
                    nivTime=2
                    
                # offset the target
                ret.image_y  += offsetY
                ret.bearing += offsetB
                
                hilo=1 # target below or above center line of camera
                if ret.image_y < h/2:
                    hilo=-1
                if hiloF is not None: # allow this to be forced
                    hilo=hiloF
                
                # BB control scheme
                delBearing = abs(ret.bearing-bearingT)
                delDist=abs(ret.image_y - imageYT)
                
                if ret.bearing < -bearingT:
                    turnvel= ret.bearing*0.02 # -0.1
                elif ret.bearing > bearingT:
                    turnvel= ret.bearing*0.01 #0.1
                if ret.image_y > imageYT:
                    linvel=0.04*ret.image_y*hilo
                elif ret.image_y<-imageYT:
                    linvel=0.015*ret.image_y*hilo
                    
                #override velocity if there is an immediate obstacle
                tv,lv=self.avoidObstacleVel(0.2)
                if (tv!=0):
                    print("goHome: ! obstacle seen during homing, avoiding")
                    turnvel=tv
                    linevel = lv
                
                self.setVel(linvel,turnvel)
                # uncomment for diagnostics
                print(self.modelName,": bearing=",round(ret.bearing,3), ", Y=",
                      round(ret.image_y,2)," P=",(self.Pose[0],self.Pose[1]),
                      " #s=",numSteps," lv=",linvel," tv=",turnvel) 
                print(self.modelName,
                 ": b={:.2f} Y={:.2f} db={:.2f} dy={:.2f} #s={:.2f} lv={:.2f} tv={:.2f} g={}".format(
                  ret.bearing,ret.image_y, delBearing, delDist,numSteps, linvel, turnvel,self.goodness))   
                        
                if numSteps>maxSteps or (turnvel==0 and linvel==0): # termination - at home view
                    self.setVel(0.0,0.0)
                    home=self._home_position
                    final=self.Pose[0:2]
                    error = np.hypot(home[0]-final[0],home[1]-final[1])
                    if numSteps>maxSteps:
                        error *= -1 # a negative error value means no convergence
                    print(self.modelName," Home ",home," Final ",final," #s=(",numSteps,"/",maxSteps,") e=",
                          round(error,2))
                    return track,error
                
                # set flag for diagnostics
                if self.debug_homingwindow:
                    cv2.imshow(display, cv2.resize(self.cameraImage,(320,240)))
                    cv2.waitKey(1) # HAVE to do this for image to show in the window
                
                numSteps += 1
                rate.sleep()
        return track,0
      
   
    #-------------------------------------------------------------------
    
    # function used for viewing live or stored camera images
    # stationary unless turnFlag is true, then rotating
    # if fakeView is none, then the live camera is displayed, else the fakeView image is displayed
    def look(self,turnFlag=False,fakeView=None,panFlag=False): 
    
        # Spin GUI for look window
        def angleGUI(ret):
            if ret==97: #a
                angle = self.loadLinkState()
                print(f'angle={angle}')
                self.spinLinkState(angle+0.2)   
            if ret==115: #s
                angle = self.loadLinkState()
                print(f'angle={angle}')
                self.spinLinkState(angle-0.2)   
            if ret==113: #q
                angle = self.loadModelState()
                print(f'angle={angle}')
                self.spinModelState(angle+0.2)   
            if ret==119: #w
                angle = self.loadModelState()
                print(f'angle={angle}')
                self.spinModelState(angle-0.2)   
            return                
                
                             
        print(self.modelName,"Just Looking..")
        self.spinLinkState(np.radians(0.0)) # look front
        cv2.namedWindow('Camera '+self.modelName, cv2.WINDOW_AUTOSIZE)
        if self.modelName[0:2]=="P":
            cv2.namedWindow('Depth '+self.modelName, cv2.WINDOW_AUTOSIZE)
        
        rate=rospy.Rate(10)
        pan_index=0
        while not rospy.is_shutdown():
            if turnFlag:
                self.setVel(0.0,0.1)
            else:
                self.setVel(0.0,0.0)
            if self.modelName[0]=="P":
                if panFlag:
                    angle=self.lookaround_angles[pan_index]
                    self.spinLinkState(np.radians(angle))
                    pan_index = ( pan_index +1 ) % len(self.lookaround_angles)
                depth = cv2.resize(self.depthImage+100,(320,240))
                cv2.imshow('Depth '+self.modelName,depth)
            if fakeView is None:
                image = cv2.resize(self.cameraImage,(320,240))
            else:
                image = cv2.resize(fakeView,(320,240))
            cv2.imshow('Camera '+self.modelName,image )
            ret=cv2.waitKey(10) # HAVE to do this for image to show in the window
            if ret==27: #ESC
                print("Look ended by window ESC")
                break
            angleGUI(ret)
            rate.sleep()
        return
   
   
    # back away randomly from a home location, for testing homing
    def moveBack(self):
        print("\nMoving back")
        turn = random.randrange(-3,3)/10.0
        print ("Turn=",turn)
        self.setVel(0.0,turn)
        rospy.sleep(2)
        backspeed=random.randrangoalDestTge(5,15)/10.0
        print("Backspeed=",backspeed)
        self.setVel(-backspeed,0.0)
        rospy.sleep(3)
        self.setVel(0.0,0.0)
        return
        
    # Select a random position to start homing
    # focus is the home position [x,y]
    # mnmxDist=[minD,maxD] is the smallest and largest radial distance
    # mnmxAngle=[minA,maxA] is the smallest and largest bearing
    # these two make a 'pizza slice' area in which the random position is chosen
    # mnmxAngDev=[mnAD,mxAD] is the max and min range of disturbance from facing home
    # returns [xs,ys,thetas] all angles in degrees
    #
    def randomStart(self,mnmxDist,mnmxAngle,mnmxAngDev,focus):
        random.seed()   
        dist = random.randrange(mnmxDist[0],mnmxDist[1])
        angle = random.randrange(mnmxAngle[0],mnmxAngle[1])
        xoffset = dist*math.cos(math.radians(angle))
        yoffset = dist*math.sin(math.radians(angle))        
        dev = random.randrange(mnmxAngDev[0],mnmxAngDev[1])      
        randompos=[focus[0]+xoffset, focus[1]+yoffset, angle-180]
        print("Randomstart: ",randompos)
        return randompos
               
    # Do a single ALV homing run
    def homingRun(self,homeImage=None):
        '''Does a trial homing run by moving back randomly from home'''
        if homeImage is None:
            print("\nSetting  home...Loc=",self.Pose[0:2], math.degrees(self.Pose[2]))
            self.SIFT_ALV(setHome=True)
            phome=[self.Pose[0],goalDestTself.Pose[1]]
            #self.moveBack()
            pstart = self.randomStart([5,20],[45,135],[0,1],phome)
            self.teleport( pstart[0],pstart[1],pstart[2] )
            rospy.sleep(2)
            print("Now at loc=",self.Pose[0:2], math.degrees(self.Pose[2]))
        else:
            print("Importing a home image")
            home=[0,0]
            self.SIFT_ALV(setHome=True,fakeHome=homeImage)         
        return self.goHome(offsetY=1) 
    #
    # function to run some homing experiments
    #
    def homingExperiment(self):

        print("ALV Experiments 1 Robot,  Gazebo experiments")
        print("making robots")
        bot1 = ALVbot('T1')
        P1=[92,122]
        
        colors=["red","green","blue","yellow","pink","orange","black","gray","purple","brown","olive","cyan"]
        fails=0
        errors = []
        for run in range(50):
            bot1.teleport(P1[0],P1[1],-90 )
            print("Run# ",run)
            #bot1.look()
            bot1.setHome()
            path,err = bot1.homingRun()
            #bot1.look()  
            if err<0:
                fails += 1
            else:
                errors.append(err)
                
            x = [ p[0] for p in path ]
            y = [ p[1] for p in path ]

            plt.scatter( x,y ,c=colors[run % len(colors)],s=5)
        plt.xlim([85,105])
        plt.ylim([120,140])
        plt.show()
        print("Fails=",fails)
        print("Average Error =",sum(errors)/len(errors))
        plt.plot(errors)
        plt.show()        
        return
        
      

       
    #--------MALV Functions-------
    #
    
    # teleport a robot to a location using the gazebo state
    # service 'backdoor' into gazebo
    # robot moves instantly
    # x and y position and orientation in degrees
    def teleport(self,x,y,angle):
        self.poseModelState(x,y,math.radians(angle))
        return
    
    
    
    #
    #
    def processCamera(self,image,method,debug=False,newYoloThreshold=-1):
    #goalDestT
        def yoloBB(top,image,i=0): # make a yolo bbox for top in image
            if len(top)>0:
                bb=BBType(top[2][0],top[2][1],top[2][2],top[2][3])
                
                color=[(0,0,255),(0,255,0),(255,0,0)][i]
                thickness=8  
                #cv2.rectangle(image,(l,t),(r,b),color,thickness)
                #left,top,right,bottom
                cv2.rectangle(image,(bb.left,bb.top),(bb.right,bb.bottom),color,thickness)
                print("YoloBB: ",top)
            return
        def maskBB(bb,image): # make a bbox for bb in image
            color=(0,0,255)
            thickness=8  
            #left,top,right,bottom
            cv2.rectangle(image,(bb[0],bb[1]),(bb[2],bb[3]),color,thickness)
            return
        def makeMask(bb,h,w): # return an image same size but masked to BB
            mask=np.zeros( (h,w), dtype=np.uint8)
            padding=-5 # take a little space on either side of the BB
            #left,top,right,bottom
            cv2.rectangle(mask,(max(0,bb[0]-padding),max(0,bb[1]-padding)),
                               (min(w,bb[2]+padding),min(h,bb[3]+padding)), 255,-1) # fill mask #255->1 !!
            return mask
        #
        
        self.yolo.showFlag=False # downt show detections window
        if newYoloThreshold<0:
            self.yolo.thresh=0.16
            doBlur=True
            #print("Process camera, method=",method)
        else:
            self.yolo.thresh=newYoloThreshold
            doBlur=False
            print("Process camera, method=",method," Ythreshold=",self.yolo.thresh)
        toplist=[]
        detlist=[]
        siftdata=[]
        features,descriptor=None,None
        maskList=[]
        regions=1
        scale=0.0
        #if not self.rFlag:
        #    h,w=self.cameraImage.shape[0],self.cameraImage.shape[1] # image dim
        #else:
        h,w=image.shape[0],image.shape[1]
        bbFullImage = [0, 0,w,h]
        mask = makeMask( bbFullImage,h,w ) # default mask is the full image
        #
        # method 1
        if (method==1): # use Yolo and top object mask
            self.yolo.doYolo(image,doBlur)                     
            toplist=self.yolo.topDetection(1) # number of objects seen by YOLO
            #
            if len(toplist)>0:
                self.last_yoloclass = toplist[0][0]
                bb = toplist[0][2]
                scale = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w)
                self.last_yoloscale=scale
                detlist.extend(copy.deepcopy( toplist )) 
                mask = makeMask(toplist[0][2],h,w)
                maskList.append(mask)
            else:
                detlist.append( ("Empty",0,(0,0,0,0)) )
                mask = makeMask((1,1,1,1),h,w)
                maskList.append(mask) 
            if debug:
                print(" processCamera: m={}, Y={}, s={:.2f}".format(method,toplist,scale))  
        # method 0 and 1                       
        if method in [0,1]: # straight SIFT or yolo 1 mask
            #print("Method 0,1:")
            features, descriptor, avgColor = self.siftImage(image,mask,verbose=debug)
            siftdata.append((features,descriptor,avgColor))
            #print("SIFT done")
            # draw the BB in the images AFTER you do the sift matching
            if descriptor is None:
                    print(" processCamera: No features extracted")
            if self.debug_drawbb and method==1 and len(toplist)>0:
                yoloBB(toplist[0], image)
            #print("Returning from process camera")
            return siftdata,detlist,maskList # fast return
            
        # method 2           
        if method==2: # SIFT and top/bottom mask
            top = 0
            regions=2
            for lim in [ int(h/2.0), h ]: #  top/bottom
                #left,top,right,bottom
                bb = [0,top,w,lim]
                mask = makeMask(bb,h,w)
                maskList.append(mask)
                features, descriptor, avgColor = self.siftImage(image,mask)
                siftdata.append((features,descriptor,avgColor))
                top = lim # move the top down
        #method 3     
        if method==3: # SIFT and right/left mask
            left=0
            regions=2
            for lim in [ int(w/2.0), w ]: #  left right
                #left,top,right,bottom
                bb = [left,0,lim,h]
                mask = makeMask(bb,h,w)
                maskList.append(mask)
                features, descriptor, avgColor = self.siftImage(image,mask)
                siftdata.append((features,descriptor,avgColor))
                left=lim # move left over
                    
         #method 4   
        if method==4: # SIFT and top/middle/bottom mask
            top =0
            regions=3
            for lim in [ int(h/3.0), int(2*h/3.0), h ]: # 10% overlap, top/middle/bottom
                #left,top,right,bottom
                bb = [0,top,w,lim]
                mask = makeMask(bb,h,w)
                maskList.append(mask)                    
                features, descriptor,avgColor = self.siftImage(image,mask)
                siftdata.append((features,descriptor,avgColor))
                top = lim # move top down
                    
        #method 5
        if method==5: # SIFT and right/middle/left mask
            left=0
            regions=3
            for lim in [ int(w/3.0), int(2*w/3.0), w ]: # 10% overlap, left/middle/right
                #left,top,right,bottom
                bb = [left,0,lim,h]
                mask = makeMask(bb,h,w)
                maskList.append(mask)                    
                features, descriptor,avgColor = self.siftImage(image,mask)
                siftdata.append((features,descriptor,avgColor))
                left=lim # move left over
                    
        # method 6
        if method==6: # SIFt and yolo top 2 objects
            regions=2
            self.yolo.doYolo(image)
            toplist=self.yolo.topDetection(2)

            for i in range(regions):
                if i>=len(toplist):
                    siftdata.append((None,None))
                    print("processCamera: **Less than 2 YOLO objects seen\n");
                    detlist.append( ("Empty",0,(0,0,0,0)) )
                    mask = makeMask((1,1,1,1),h,w)
                    maskList.append(mask)   
                else:
                    self.last_yoloclass=[toplist[0][0], toplist[1][0]]
                    detlist.extend( copy.deepcopy( toplist )) 
                    mask = makeMask(toplist[i][2],h,w)
                    maskList.append(mask)
                    features, descriptor,avgColor = self.siftImage(image,mask)
                    siftdata.append((features,descriptor,avgColor))
            #draw BB AFTER you do the SIFT
            for i in range(regions):
                if i<len(toplist):
                    print(i,end=" ")
                    yoloBB(toplist[i],image,i)
                        
        # method 7
        if method==7: # SIFt and yolo top 3 objects
            regions=3
            self.yolo.doYolo(image)
            toplist=self.yolo.topDetection(3)
            
            for i in range(regions):
                if i>=len(toplist):
                    siftdata.append((None,None))
                    detlist.append( ("Empty",0,(0,0,0,0)) )
                    mask = makeMask((1,1,1,1),h,w)
                    maskList.append(mask)                           
                    print("processCamera: **Less than 3 YOLO objects seen; dummy sift/detection added\n");
                else:
                    self.last_yoloclass=[toplist[0][0], toplist[1][0], toplist[0][2]]
                    detlist.extend( copy.deepcopy( toplist ))     
                    mask = makeMask(toplist[i][2],h,w)
                    maskList.append(mask)
                    features, descriptor,avgColor = self.siftImage(image,mask)
                    siftdata.append((features,descriptor,avgColor))
            #draw BB AFTER you do the SIFT
            for i in range(regions):
                if i<len(toplist):
                    print(i,end=" ")
                    yoloBB(toplist[i],image,i)

        # save images
        #cv2.imwrite(self.modelName+"Camera"+str(index)+".jpg",cv2.resize(image,self.output_resolution))
        
        # look at what Yolo produced
        #for i in range(regions*index,regions*(index+1)):lookaround
        #    print( detlist[i][0] )
            
        # Show the results of the image analysis for debugg
        #
        if self.debug_showmask: # modify this test to show images during lookaround
            print("processCamera DEBUG: Showing detections for method=",method)
            cv2.imshow('Camera '+self.modelName, 
                        cv2.resize(image,self.output_resolution))
            ret=cv2.waitKey(0) # HAVE to do this for image to show in the window
            for i in range(regions):
                if method in [1,6,7] and len(toplist)>0:
                    print("Object class is ",toplist[i])
                else:
                    continue
                cv2.imshow('Camera '+self.modelName, 
                            cv2.resize(maskList[i],self.output_resolution))
                ret=cv2.waitKey(0) # HAVE to do this for image to show in the window
                    
                gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                img=cv2.drawKeypoints(gray,siftdata[i][0],image)
                cv2.imshow('Camera '+self.modelName, 
                            cv2.resize(img,sself.output_resolution))
                ret=cv2.waitKey(0) # HAVE to do this for image to show in the window
            #
            #
        self.lastmethod = index # remember how this visual data was collected
        return siftdata,detlist,maskList
    
    
    
    # function used to generate panorama around the robot
    # sets self.pancam and self.pansift but also returns these two
    #
    # quitflag False will stay in a loop display the detections
    # method will determine what is stored
    # =0, don't use Yolo and don't have a SIFT mask
    # =1, use Yolo and make a SIFT mask around the top object
    #
    #
    def lookAround(self,quitFlag=True, method=0, imageList=None): 
        #
        print("Entering LookAround Function")
        useCamera = True # get images from the actual camera
        if imageList is not None:
            useCamera=False
        if len(self.panocam)>0 and not self.panomoved and method==self.lastmethod:
            print("Look ",self.modelName," using EXISTING images.")
            useCamera=False # just use the images you already have, but reprocess them
            if len(self.panosift)>0:
                print("Look ",self.modelName," using EXISTING images and EXISTING SIFT/detections.")
                return self.panocam, self.panosift, self.panodet ,0.0
        print(self.modelName," Looking..P@({},{})".format(self.Pose[0],self.Pose[1]))
 
        rate=rospy.Rate(10)
        angles = self.lookaround_angles
        images=[]
        siftdata=[] # to allow this to be variably sized
        detlist=[] # [None]*len(angles)
        index=0
        #        
        if self.modelName[0:2]=="PR": # real pioneer, has its own function for this
            self.getPTUPanorama()

        # modifications to handle a true panorama*** 07/23
        if method==10: # do a true panorama image
            panorama = self.makeTruePanorama()
            siftdata,detlist = self.processTruePanorama(panorama)
            if len(detlist)>0:
                for det in detlist:
                    print(det)
        else:     
            while not rospy.is_shutdown() and index<len(angles):
                #
                if not imageList is None:
                    print("Using saved image #",index)
                    target = imageList[index]
                elif self.modelName[0:2]=="PR":
                    print("PR model image list set index=",index)
                    target = self.panImageList[index]
                elif useCamera:
                    target = None # just for completeness
                else:
                    target = self.panocam[index]
                
                if self.modelName[0:2]=="PR": 
                    print("PR Cam:", angles[index])
                    images.append(target)
                elif useCamera:
                    if self.simFlag: # simulated P or T robot
                        self.spinModelState((math.pi/180.0) *angles[index])
                    else: # real TR robot
                        self.spin( (math.pi/180.0) *angles[index] )
                    print(self.modelName,"Cam: ",angles[index])
                    img = copy.deepcopy(self.cameraImage)
                    if self.rFlag: # real robot but use file
                        fname=self.modelName+"Camera"+str(index)+".jpg"
                        print("lookAround: real robot but will use stored image: ",fname)
                        img = cv2.imread(fname)
                
                    images.append( img)
                else:
                    print("STORED Cam: ",angles[index])
                    images.append( copy.deepcopy(target) )
                
                sList,dList,mList = self.processCamera(images[index],method,debug=True)
                siftdata.extend(sList)
                detlist.extend(dList)
                # save images
                if self.debug_savecamera and useCamera:
                    # don't resize the saved images since you need them as goals
                    cv2.imwrite("./Camera/"+self.modelName+"Camera"+str(index)+".jpg",images[index]) #cv2.resize(images[index],self.output_resolution))# cv2.resize(images[index],(640,480)))
                #display images
                if self.debug_showlookaround:
                     print(images[index].shape)
                     cv2.imshow('Camera '+self.modelName, 
                         cv2.resize(images[index],self.output_resolution))
                     ret=cv2.waitKey(0) # HAVE to do this for image to show in the window
             
                index = index+1
                if not quitFlag and index==len(angles):
                    index=0
                rate.sleep()
                #endloop
            #end if not a true panorama
        print("Panorama complete\n")
        self.panocam = images
        #print("Length of image  list is ",len(images))
        self.panosift = siftdata
        self.panodet = detlist
        #print("Length of detections list is ",len(detlist))
        self.panomoved=False
        self.lastmethod=method
        #if self.simFlag: # simulated robot
        #    self.spinModelState(0.0)
        #else: # real robot
        #    self.spin( 0.0 )
        bc_start,bc_end=0,0
        if self.bcFlag and imageList is None: # include BC, but only if it wasnt from BC
            print("Updating BC for robot:",self.modelName)
            #send images list to BC
            bc_start = time.time()      
            UpdatePanoramicView(self,self.modelName,images) 
            # Add execution time to blockchain metrics
            bc_end = time.time()
            print("** Updating BC for robot:",self.modelName," t=",bc_end-bc_start)
        return    images,siftdata,  detlist, (bc_end- bc_start)
        
    # save the camera in a file, does no checking!
    def saveCamera(self,fileName):
        image = self.cameraImage
        cv2.imwrite(fileName, image)
        print("Current camera image saved in ",fileName)
        return
        
    #
    # Make a panorama by adding in extra images at the angular offset, then blur
    #
    #
    def makeTruePanorama(self):
        # rotate the robot, collect images every imageInc degrees and store to a list,
        # then use opencv to make a single panorama image
        imageIncDeg=2.5 # every this many degrees take a picture
        imageInc=math.radians(imageIncDeg) # 40 degree increments=>9 imges,60 degree FOV => 20 degree overlap
        FOV = 60 # fov of the camera
        overLap = FOV - imageIncDeg # how much each image overlaps the next
        incThresh=math.radians(0.5) # stop witrhin this of the target angle
        startPose=self.Pose[2] # angle the pano starts at
        lastPose=self.Pose[2] # angle last image taken at
        images=[]
        firstFlag=True
        #
        print("Starting panoscan ",abs(self.Pose[2]-startPose),incThresh,firstFlag)
        while abs(self.Pose[2]-startPose)>incThresh or firstFlag: #skip first termination
            images.append( cv2.resize(self.cameraImage,self.output_resolution) ) #took image of this size
            self.setVel(0,-0.2) # rotating at this speed
            rospy.sleep(0.05)
            while abs(self.Pose[2]-lastPose)<imageInc and (abs(self.Pose[2]-startPose)>incThresh or firstFlag):
                rospy.sleep(0.05)
            lastPose=self.Pose[2]
            firstFlag=False
            #print("L ",abs(self.Pose[2]-startPose),incThresh,firstFlag)
            #end while
        self.setVel(0,0) # all done
        numImages = len(images)-1 # ignore the last one, its a duplicate
        print("Scan done, collected ",numImages)
        # save the images for diagnostoc purposes
        '''
        for i in range(numImages):
            fileName=self.modelName+"Image"+str(i)+".jpg"
            cv2.imwrite(fileName, images[i])
        '''
        # now copy these images into a panorama
        border = round((images[0].shape[1] * overLap) / FOV ,0)
        height_pano = int(images[0].shape[0])
        image_width = int(images[0].shape[1])
        width_pano = int((image_width-border)*numImages+border)
        print("FOV=",FOV," w=",image_width," border=",border)
        print("Pano size, h=",height_pano," w=",width_pano)
        panorama = np.zeros((height_pano, width_pano, 3),dtype=np.uint8)
        for i in range(numImages):
            src = images[i]
            offset= int(i*(image_width-border))
            #print("Make pano, i=",i," offset=",offset)
            #merge the images by adding half old and half new
            alpha,beta=0.5,0.5
            panorama[0:height_pano, offset:offset+image_width,0:3   ]=np.uint8(
                alpha* src[0:height_pano, 0:image_width,0:3] + 
                beta*panorama[0:height_pano, offset:offset+image_width,0:3   ]  )        
 
        fileName=self.modelName+"Panorama.jpg"
        
        # Create the sharpening kernel
        #s,m=1,9
        #kernel = np.array([[-s,-s,-s], [-s,m*s,-s], [-s,-s,-s]])
        # unsharp kernel
        #kernel = (-1.0/256.0)*np.array([[1,4,6,4,1],[4,16,24,16,4],[6,24,-476,24,6],
        #                                [4,16,24,16,4],[1,4,6,4,1]])
        # Apply the sharpening kernel to the image using filter2D 
        # sharpening makes yolo worse, blurring removes the colum artifacts better
        spanorama = cv2.blur(panorama,(3,3))   
        #panorama = cv2.filter2D(spanorama, -1, kernel)
        #spanorama = cv2.filter2D(panorama, -1, kernel)
        cv2.imwrite(fileName,spanorama)
        print(self.modelName,"Panorama computed.")
        return spanorama
    #
    # get the yolo detections for a panorama, make a mask for each one, and get features for each
    #
    def processTruePanorama(self,panorama,method=10):
        # return whatever feature processing you are doing on the full image
        self.yolo.showFlag=True # downt show detections window
        self.yolo.thresh=0.06
        
        wp,hp = panorama.shape[1],panorama.shape[0] #full pano size
        wy =  self.output_resolution[0] # this is the size we want to scan
        n = int(wp/wy)
        print("Yolo scan of panorama wp=",wp," wy=",wy," n=",n)
        
        detlist=[]
        for i in range(2*n+1): #wil do scans at 0,wy/2,wy etc, and last one is whats left
            if (i<2*n):
                offset = int(i*wy/2)
            else:
                offset = int(wp-wy)
            image = copy.deepcopy( panorama[0:hp,offset:offset+wy] )
            
            self.yolo.doYolo(image)
            numDetections=1 # how many yolo detections to do
            for det in self.yolo.topDetection(numDetections): # fix the bb coordinates
                print("Offset ",(offset,offset+wy)," Det: ",det)
                bb=det[2]
                newdet=[det[0],det[1],[bb[0]+offset,bb[1],bb[2]+offset,bb[3]]]
                cv2.rectangle(image,(bb[0],bb[1]),(bb[2],bb[3]),(255,0,0),2)
                cv2.imshow('Image Detections', cv2.resize(image,self.output_resolution) )
                cv2.waitKey(0) 
                detlist.append(newdet)
        # draw any detections on the panorama, for diagnostics
        for det in detlist:
            bb=det[2]
            cv2.rectangle(panorama,(bb[0],bb[1]),(bb[2],bb[3]),(255,0,0),2)
        w,h=self.output_resolution[0],self.output_resolution[1]
        cv2.imshow('Panorama Detections', cv2.resize(panorama,(int(w*6.3),h)) )
        cv2.waitKey(0)    
        return 0,detlist
        #
        for i in range(len(toplist)):
            #
            #self.last_yoloclass = toplist[0][0]
            bb = toplist[i][2]
            scale = (bb[2]-bb[0])*(bb[3]-bb[1]) / (h*w)
            #self.last_yoloscale=scale
            mask = makeMask(toplist[i][2],h,w)
            maskList.append(mask)
            features, descriptor, avgColor = self.siftImage(panorama,mask)
            featlist.append( (features,descriptor) )
        #
        return featlist,detlist
            
    #
    #matchAngle will return the pan angle for this match
    #given the method used to make the match
    #
    def matchAngle(self,best,method,position,image_width=None):
        #first coordinate is the self coordinate
        #method: 0,1: just 1 per index, 2,3,6: 2 per index, 4,5,7: 3 per index
        majorIndex,minorIndex= -1, -1
        #major index is the index in panosift and minor index is which
        # item in panosift
        if method in [0,1]:
            majorIndex = best
        elif method in [2,3,6]:
            majorIndex = best // 2
            minorIndex = best - 2*majorIndex
        elif method in [4,5,7]:
            majorIndex = best // 3
            minorIndex = best - 3*majorIndex
            
        #print("best=",best," majorIndex=",majorIndex," minorIndex=",minorIndex)
        FOV = 62.2 # raspberry Pi camera
        if self.modelName[0:2]=="PR": 
            FOV = 86 # Intel realsense D435
            
        if image_width is None:
            image_width = self.cameraImage.shape[1]

        imageAngle = -(position - image_width/2) * (FOV/image_width)

        angleDelta=60 # degrees between images in the panosift array
        baseAngle = self.lookaround_angles[0]+majorIndex*angleDelta
        fullAngle = baseAngle+imageAngle
        if fullAngle>180:
            fullAngle -= 360
        if fullAngle<-180:
            fullAngle += 360
        #print("matchAngle: X ",int(position)," width ",image_width," baAngle",baseAngle," imAngle",imageAngle," ->",fullAngle)
        return fullAngle
        
    #
    # colormatch
    #
    def colorMatch(self,c1,c2):
        c1s=sum(c1)
        nc1 = [c/c1s for c in c1]
        c2s = sum(c2)
        nc2 = [c/c2s for c in c2] # normalized color
        dc=0.0
        for i in range(len(c1)):
            dc += abs(nc1[i]-nc2[i])
        #print("Color difference match: ",dc)
        return dc 
    #
    # Match a self panorama to a given panorama
    # match method is the same no matter the look method
    # and just goes through all the discriptors
    # for method0 and 1 panosift and panocam are the same length
    # for other methods panosift will be n times bigger than panocam
    # where n is the number of masks in each image of the panorama
    #
    # pan1[0] is panocam and pan1[2] is panorama_descriptors
    # (bot.panocam,bot.panosift,both.panodet)
    #
    def matchPanoramaMatrix(self,pan1):
        def testRange(minqx,maxqx,qx):
            # adjust min/max range values based on data qx
            if minqx>qx:
                minqx=qx
            if maxqx<qx:
                maxqx=qx
            return minqx,maxqx
        def bbinflate(bb,sh): # inflate bb by a margin
            m = 325
            h,w=sh[0],sh[1]
            fbb=[0,0,0,0] #bb is a tuple
            fbb[0] = max(0,bb[0]-m) #t
            fbb[1] = max(0,bb[1]-m) #l
            fbb[2] = min(w,bb[2]+m) #b
            fbb[3] = min(h,bb[3]+m) #r
            return fbb

        dimPano=len(self.panosift)
        dimFactor = int(dimPano / len(self.panocam)) # to map from panosift topanocam
        #print("Match: dimPano=",dimPano," dimFactor=",dimFactor)
        if dimPano != len(pan1[1]):
            print("matchPanorama 1SM: input argument size is wrong #arg,#self=",len(pan1[1]),dimPano)
        maxBadCost=999
        mM = np.full((dimPano,dimPano),maxBadCost) # match matrix
        pqM = np.zeros((dimPano,dimPano)) # match position matrix, self
        ptM = np.zeros((dimPano,dimPano)) # match position matrix, pan1
        bbM = [[[0,0,0,0] for i in range(dimPano)] for j in range(dimPano)] ## BB for each match
        aC =   np.zeros((dimPano,dimPano)) #sum avgcolor difference
        minMatches = self.sift_minmatches #10 # at least this number
        ransacError = self.sift_rerror # range 1 to 10
        #print(" Match: calling matcher...")
        if self.usedetector=="SIFT":
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        elif self.usedetector=="ORB":
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        elif self.usedetector=="SURF":
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        elif self.usedetector=="SPSG":
            bf =self.spsg_matching
        else:
            print("MatchPanorama: feature detector is not set")
            exit()

        #bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
        for i in range(dimPano):
            self.matchImages[i]=[None]*dimPano
            for j in range(dimPano): 
                selfd = self.panosift[i] # panorama features,descriptors,avgColor
                pand = pan1[1][j] # panorama features,descriptors,avgColor
                if self.usedetector=="SPSG":
                    #avgColor=self.colorMatch(selfd[2],pand[2]) # check color properties
                    if self.panodet[i][0] == "Empty" or pan1[2][j][0] == "Empty":
                        #print("findcommonlandmark: SPSG ",(i,self.panodet[i][0]),
                        #   (j,pan1[2][j][0])," no Yolo detections, skipping")
                        continue
                    bb0 = bbinflate(self.panodet[i][2],self.panocam[i].shape)
                    bb1 = bbinflate(pan1[2][j][2],pan1[0][j].shape)
                    #im0 = cv2.blur(cv2.cvtColor(self.panocam[i],cv2.COLOR_BGR2GRAY),(3,3))
                    #im1 = cv2.blur(cv2.cvtColor(pan1[0][j],cv2.COLOR_BGR2GRAY),(3,3))
                    im0 = cv2.cvtColor(self.panocam[i],cv2.COLOR_BGR2GRAY)
                    im1 = cv2.cvtColor(pan1[0][j],cv2.COLOR_BGR2GRAY)
 
                    mim0 = np.full(im0.shape,130) # kind of gray
                    mim1 = np.full(im1.shape,130) # kind of gray
                    mim0[0:bb0[3]-bb0[1],0:bb0[2]-bb0[0]] = im0[bb0[1]:bb0[3],bb0[0]:bb0[2]]
                    mim1[0:bb1[3]-bb1[1],0:bb1[2]-bb1[0]] = im1[bb1[1]:bb1[3],bb1[0]:bb1[2]]
                    #cv2.imwrite("match0-"+str(i)+".jpg",mim0) # test the BB is good
                    #cv2.imwrite("match1-"+str(j)+".jpg",mim1)
                    #inp0 = frame2tensor(cv2.cvtColor(self.panocam[i],cv2.COLOR_BGR2GRAY),self.spsg_device)
                    #inp1 = frame2tensor(cv2.cvtColor(pan1[0][j],cv2.COLOR_BGR2GRAY),self.spsg_device)
                    inp0 = frame2tensor(cv2.blur(mim0,(5,5)),self.spsg_device)
                    inp1 = frame2tensor(cv2.blur(mim1,(5,5)),self.spsg_device)

                    pred = bf({'image0': inp0, 'image1': inp1})
                    pred = {k: v[0].cpu().numpy() for k, v in pred.items()}
                    kpts0, kpts1 = pred['keypoints0'], pred['keypoints1']
                    matches, conf = pred['matches0'], pred['matching_scores0']
                    # Keep the matching keypoints.
                    valid = matches > -1
                    mkpts0 = kpts0[valid]
                    mkpts1 = kpts1[matches[valid]]
                    #print('mkpt0 ',mkpts0[0])
                    mconf = conf[valid]
                    sc=0.0
                    if len(mconf)>0:
                        sc = mconf.sum()/len(mconf)
                    goodness = 100.0*(1.0-sc)
                    if self.debug_showmatching:
                        print("SPSG Confid: ",(i,j),":",sc," len ",len(mconf),' goodness=',goodness)
                    ml = len(mconf)
                    matching_features = [ cv2.KeyPoint(float(f[0]),float(f[1]),0) for f in mkpts1 ]
                    home_features = [ cv2.KeyPoint(float(f[0]),float(f[1]),0) for f in mkpts0 ]
                    mask = valid
                    qx,tx=1,1
                    minqx, minqy, maxqx, maxqy, mintx, minty, maxtx, maxty=1,1,1,1,1,1,1,1
                    aC[i][j] = None
                    ml = max(1,ml)
                    #print(" inliers ",ml,end=",")
                    self.inliers = 0 #ml 
                    #if ml<minMatches: # too few matches, was /2                                        
                    #    continue
                    #            
                    #Sufficient good matches to record
                    if ml>2:
                        mM[i][j] = float( max(1.0,goodness-0.25*ml))
                    #print("SPSG |image0f|=",len(home_features)," |image1f|=",len(matching_features))
                else: # SIF/SURF/ORB matching
                    #selfd = self.panosift[i] # panorama features,descriptors,avgColor
                    #pand = pan1[1][j] # panorama features,descriptors,avgColor
                    if selfd[1] is None or pand[1] is None: # no descriptors 
                        #print(i,j," -> one of these has no dscriptions")       
                        continue
                    avgColor=self.colorMatch(selfd[2],pand[2]) # check color properties
                    matches = bf.match(selfd[1],pand[1]) #   bf.knnMatch(selfd[1],pand[1], k=2)
                    bestmatch=matches
                    #print(len(bestmatch),end=":")
                    if len(bestmatch)<minMatches: # too few matches                                          
                        continue
                    #filter these best matches using RANSAC                                   
                    srcpts = np.float32([selfd[0][m.queryIdx].pt for m in bestmatch]).reshape(-1,2)
                    dstpts = np.float32([ pand[0][m.trainIdx].pt for m in bestmatch]).reshape(-1,2)
                    H, mask = cv2.findHomography(srcpts,dstpts, cv2.RANSAC, ransacError)
                    # calculate the goodness and average X coordinate for these inlier matches
                    ml = 0
                    goodness=0.0
                    qx,tx=0.0,0.0
                    qy,ty=0.0,0.0
                    # BB range for the mapping
                    minqx,maxqx,mintx,maxtx=10000,0,10000,0
                    minqy,maxqy,minty,maxty=10000,0,10000,0
                    for k in range( len(srcpts) ):
                        if mask[k]:
                            qx += srcpts[k][0]
                            tx += dstpts[k][0]
                            minqx,maxqx=testRange(minqx,maxqx,srcpts[k][0])
                            mintx,maxtx=testRange(mintx,maxtx,dstpts[k][0])
                            minqy,maxqy=testRange(minqy,maxqy,srcpts[k][1])
                            minty,maxty=testRange(minty,maxty,dstpts[k][1])
                            goodness += bestmatch[k].distance
                            ml += 1 # count inliers
                    aC[i][j] = avgColor
                    # set the match and average X arrays
                    ml = max(1,ml)
                    #print(" inliers ",ml,end=",")
                    self.inliers = ml
                    if ml<minMatches: # too few matches, was /2                                        
                        continue
                    #            
                    #Sufficient good matches to record
                    mM[i][j] = goodness / ml
                #mM[j][i]=goodness/ml
                pqM[i][j] = qx/ml
                #pqM[j][i] = qx/ml
                ptM[i][j] = tx/ml 
                #ptM[j][i] = tx/ml    # center of all matches
                bbM[i][j] =  [minqx, minqy, maxqx, maxqy, mintx, minty, maxtx, maxty] 
                #bbM[j][i] = [minqx, minqy, maxqx, maxqy, mintx, minty, maxtx, maxty] 
                iParent = i // dimFactor # maps pansift into panocam image that generated sift
                jParent = j // dimFactor
                #print("Storing matchimage: i=",i," j=",j)
                if self.usedetector=="SPSG":
                    mh,mw=self.panocam[iParent].shape[0],self.panocam[iParent].shape[1]
                    im=np.full((mh,2*mw),0)
                    im[0:mh,0:mw]=mim0[0:mh,0:mw]
                    im[0:mh,mw:2*mw]=mim1[0:mh,0:mw]
                    self.matchImages[i][j]=im
                    #cv2.imwrite("Rawmatch-"+str(i)+"-"+str(j)+".jpg",im) # test
                else:
                    img = cv2.drawMatches( self.panocam[iParent],selfd[0],  pan1[0][jParent],pand[0],
                                       matches1to2=bestmatch,
                                       matchesMask=mask.ravel().tolist(),outImg=None,flags=2)
                    #print("Storing matchimage: i=",i," j=",j)
                    self.matchImages[i][j]= cv2.resize(img,(1280,480))
             
                #print(" stored=",mM[i][j])
                #self.matchImages[j][i] = img
                '''
                print("Display of matches for self=",i," bot=",j," match=",mM[i][j]," enter q in image to end preview")
                print("Self/qx ",qx/ml," bot/tx ",tx/ml)
                cv2.imshow("matches", cv2.resize(img,self.output_resolution)))
                cv2.waitKey(0)
                '''
                #
                # END for loops
            #print(".")
            #
        return mM,pqM ,ptM,bbM,aC
            

    # check if the home location is in view and turn in its general direction
    # return True if possile, False Else plus the direction/angle
    #
    def turn2Home(self,method=1,repeat=0,move=True):
        if self._home_sift_tuple==[None,None]:
            print("Home has not been set.")
            return False,None,None

        # set goodnes of match threshold
        if self.modelName[0]=='P':
            threshold=150 # higher camera seems to have much better results
        else:
            threshold=200 # 200 # turtlebot camera not as good positioning
        if self.usedetector=="ORB":
            threshold = self.homeThreshold # whatever was set for this home image
        elif self.usedetector=="SPSG":
            threshold = self.spsg_match
        if self.debug_showmatching:
            print("\nMALV: turn2Home...threshold=",threshold," detector=",self.usedetector," method=",method)    
        self.lookAround(method=method) # generate panorama, will skip if not moved
        if self.debug_showmatching:
            print("MALV: turn2home looking done; comparing")
        angle=None # sentinel to detect if we see home
        matches=[]
        for i in range(len(self.panocam)): # look in each direction
            success = self.compareHome(self.panocam[i],i)
            if self.debug_showmatching:
                print("MALV: turn2home checking ",self.lookaround_angles[i]," returns ",success,self.goodness," thresh:",threshold)
            if success and self.goodness<threshold: # something was matched in that direction
                matches.append(self.goodness)
            else:
                matches.append(1000)
        if self.debug_showmatching:
            print("\n **** Turn2Home matches:",matches,"\n")
        best = min(matches)
        besti=matches.index(best)
        if best<threshold:
            angle=self.lookaround_angles[besti]
            print("Best Angle: ", angle)
            #print("Home detected i={}, angle={}, goodness={}".format(besti,angle,best))
            #print("Home in view. Turning to {}".format(angle))
            #cv2.imshow('LookaroundCamera '+self.modelName, cv2.resize(self.panocam[besti],self.output_resolution))
            #cv2.waitKey(0) # show the new view
            if move:
                self.spinModelState(math.radians(angle) )
            if self.debug_showturn2home:
                cv2.imshow('LookaroundCamera '+self.modelName, cv2.resize(self.cameraImage,self.output_resolution))
                cv2.waitKey(0) # show the new view
            return angle!=None,i,angle,best 
        else:
            #print("MALV: turn2home, best was ",best," but threshold ",threshold)
            if repeat>0:
                self.panomoved=True
                return self.turn2Home(method,repeat-1)
        return False,None,None,None


    

    #--------------END OF ALVbot CLASS---------------------

#
# Non class find common landmark between robots
# skipFlag is used to skip blockchain

def findCommonLandmark(bot1,bot2,usingMethod,skipFlag=False): 
    #
    # check if we have already computed this common landmrk
    robot1 = bot1.modelName
    robot2 = bot2.modelName
    global gClDict     
  
    if inCLDict(robot1,robot2): #  already computed this at block chain
        clList=getCLDict(robot1,robot2)
        print("M_ALV2: findCommonLandmark: returning a *precomputed* list ",robot1,robot2,len(clList))
        return clList
    else: 
        print("M_ALV2: regular findCommonLandmark running ",robot1,robot2)
      
      
    bot2BCimages=None 
    if bot1.bcFlag and not skipFlag:
        print("Getting BC data for robot2:",bot1.modelName)
        bot2BCimages = None
        bc_start = time.time()
        _,bot2BCimages = RetrievePanoramicView(bot1.modelName)
        #save_metrics(bot1.modelName, "read", time.time()- bc_start)
    #
    writeImageFlag=True
    if bot1.debug_showmatching:
        print("findcommonlandmark: Lookaround using Method ",usingMethod)
    bot1.panomoved=False
    bot2.panomoved=False
    bot1.lookAround(quitFlag=True,method=usingMethod)
    bot2.lookAround(quitFlag=True,method=usingMethod,imageList=bot2BCimages) 
    bot = bot2
    
    if bot1.debug_showmatching:  
        print("findcommonlandmark: Matching Pan1 and Pan2.")
    m,p1,p2,bb,ac = bot1.matchPanoramaMatrix( (bot.panocam,bot.panosift,bot.panodet) )
    # match matrix m, matrix of bot1 landmark centers p1, bot2 centers p2, match bbox bb
    #print(m)
    h,w=bot.panocam[0].shape[0],bot.panocam[0].shape[1]
  
    numViews = len(bot1.lookaround_angles)
    avcost = np.zeros((numViews,numViews))
    mncost = np.zeros((numViews,numViews))
    
    regions=1 # how many regions for this method
    if usingMethod in [2,3,6]:
        regions=2 # top/bottom or left/right SIFT
    elif usingMethod in [4,5,7]:
        regions=3 # top/middle/bot, left/middle/right SIFT and Yolo/3
        
    evaluateGroupMatches=False # do n-to-n matches as well as 1-to-1

    optmat=[] #optimum assignments
    if (usingMethod>1):
        print("findcommonlandmark: Doing linear sum assignment matrix")
        for i in range(numViews): # one for each camera view
            optrow =[] # optimum assignments
            for j in range(numViews):
                #print("Lookaround: submatrix[",regions*i,regions*(i+1),"][",regions*j,regions*(j+1),"]")
                costMatrix = m[regions*i:regions*(i+1),regions*j:regions*(j+1)] # block from match matrix dim regions^2
                #print("Cost submatrix ",costMatrix)
                rowi,coli = optimize.linear_sum_assignment(costMatrix)
                #print("Opt assignment:",rowi,coli)
                avcost[i][j] = int(costMatrix[rowi,coli].sum() / regions) # average cost
                mncost[i][j] = int(costMatrix[rowi,coli].min()) # min cost
                rowi = rowi+i*regions # restore indices from avcost array to match array
                coli = coli+j*regions 
                optrow.append( (rowi,coli) )
            optmat.append( optrow ) 

    #print(avcost)

    
    seenWI = [] # surpress redundant wholeimage landmarks
    seenSI = [] # surpress redundant subimage landmarks
    bestMatches=[] # list of best matches identified
    
    for i in range(numViews): # one for each camera view
             
        if bot1.usedetector=="SIFT":
            bestThreshold=bot1.siftmatch #0 #goodness less than this is a match
        elif bot1.usedetector=="ORB":
            bestThreshold=bot1.orbmatch
        elif bot1.usedetector=="SURF":
            bestThreshold=bot1.surfmatch
        elif bot1.usedetector=="SPSG":
            bestThreshold=bot1.spsg_match
        else:
            print("findcommonlandmark: feature detector not set")
            exit()
        if bot1.debug_showmatching:
            print("findcommonlandmark: detector=",bot1.usedetector," th=",bestThreshold)
        
        score=0
        avscore=0
        maxscore=0
        dMatch=[0,0]
        #every usingMethod does this evaluation first; may be multiple for other than whole image methods
        for j in range(regions):
            bestvalue = m[i*regions+j].min()
            #print("findcommonlandmark: WHOLEIMAGE match: camindex=",i,' region',j,' mat row=',i*regions+j," ***best=>",bestvalue)

            if 0< bestvalue*1<bestThreshold: # zero is out
                bestList = np.where( m[i*regions+j]==bestvalue )
                if bot1.debug_showmatching:
                    print("findcommonlandmark: WHOLEIMAGE match: camindex=",i,' region',j,' mat row=',i*regions+j," ***best=>",bestvalue)
                #print("findcommonlandmark: Number of best wholeimage matches ",len(bestList)," threshold was ",bestThreshold)
                #print("bestList=",bestList)
                for bIndex in bestList[0]:
                    #print("best list Index = ",bIndex)
                    dMatch=(i*regions+j,bIndex)
                    if not dMatch in seenWI: # surpress redunant reports
                        bOffset = bIndex % regions
                        if usingMethod in [1,6,7]: # bot1.panodet[ int(dMatch[0]/dimFactor) ] != None:
                            # this is a yolo method
                            index1=dMatch[0]
                            index2=dMatch[1]
                            d1 = bot1.panodet[ index1 ]
                            d2 = bot2.panodet[ index2 ] 
                            cDiff = ac[index1][index2]
                            #print("findcommonlandmark: Yolo1 is "+d1[0]+" Yolo2 is "+d2[0])
                            if d1[0]!=d2[0]: # objects are not the same
                                #print("     bot1 sees a ",d1[0]," and bot2 sees a ",d2[0],"; no match")
                                pass
                            elif bot1.usedetector=="ORB" and cDiff>bot1.acmatch and bestvalue>(bestThreshold*0.9) and bot1.simFlag:
                                print("     rejected by color match at this score (ORB only)",cDiff,bot1.acmatch,bestvalue,bestThreshold*0.9)
                            else:
                                angle1 = bot1.matchAngle(dMatch[0],usingMethod,p1[dMatch[0]][dMatch[1]],w) # index, method & location
                                angle2 = bot2.matchAngle(dMatch[1],usingMethod,p2[dMatch[0]][dMatch[1]],w) # index, method & location
                                modBestvalue = bestvalue + (100 - bot1.inliers)
                                newMatch=[modBestvalue,angle1,angle2,dMatch]
                                bestMatches.append( newMatch )
                                uniqueID = str(int((time.time() % 100)*1000))
                                #print("Match score=",bestvalue," colordifference=",cDiff, " modbestscore=",modBestvalue)
                                fname = "CommonLandmark"+uniqueID+str(dMatch[0])+"-"+str(dMatch[1])+".jpg"
                                #
                                if writeImageFlag and not skipFlag:
                                    print("Writing Match Image: "+fname)
                                    cv2.imwrite(fname,bot1.matchImages[index1][index2])
                                    #cv2.resize(bot1.matchImages[index1][index2],(1280,480)))
                        #seenWI.append(dMatch)
                        #seenWI.append((dMatch[1],dMatch[0]))
            #else:
                #print("Skipped >threshold match\n")
 

        # this evaluation additionally other than whole image methods 0,1
        if (usingMethod>1 and evaluateGroupMatches):
            bestvalue = avcost[i].min()
            print("Lookaround: SUBIMAGE match: row=",i," best=",bestvalue)
            
            if bestvalue<=bestThreshold: # 
                bestList = np.where( avcost[i]==bestvalue )      
                print("Lookaround: Number of best subimage matches ",len(bestList)," threshold=",bestThreshold)
                scoreList=[0.0]*regions
                score=0
                for bIndex in bestList[0]:
                    print("Lookaround: opt assignment is ",optmat[i][bIndex])
                    rowi = optmat[i][bIndex][0] # retrieve the assignments
                    coli = optmat[i][bIndex][1] 
                    
                    zerocount=0 # ho wmany bad matches were skipped
                    print("Lookaround: Eval ",end="")
                    for rIndex in range(regions):
                        dMatch=(rowi[rIndex],coli[rIndex])
                        cost=m[rowi[rIndex],coli[rIndex]]
                        
                        newMatch=[cost,dMatch]
                        bestMatches.append( newMatch )

                        print(rIndex,":",rowi[rIndex],"<->",coli[rIndex],"@",cost,end=" ")
                        rParent = rowi[rIndex] // regions
                        rOffset = rowi[rIndex] % regions
                        cParent = coli[rIndex] // regions
                        cOffset = coli[rIndex] % regions
        # end of if group matches
    bestMatches.sort()
    # each common landmark [modBestvalue,angle1,angle2,dMatch] - whole image anyway
    #print("From CL: ",bestMatches)
    return bestMatches
    
 # version of findcommonlandmark that is called by blockchain
 
def CommonLandmarkPanos(bot1, pano1, pano2, robot1, robot2):
  #interface to findcommonlandmark for the blockchain simulation


  if not bot1.bcValidateFlag:
      #print("CommonlandmarkPanos: NO VALIDATION will be done.")
      return True # bypass validation in BC

  global gClDict     
  #print("CommonLandmarkPano: r1=",robot1," r2=",robot2)
   
  if inCLDict(robot1,robot2): #  already computed this at block chain
      clList=getCLDict(robot1,robot2)
      #print("M_ALV2: CommonLandmarkPanos: returning a *precomputed* list ",robot1,robot2,len(clList))
      return clList
  #else: 
  #    print("M_ALV2: regular CommonLandmarkPanos running ",robot1,robot2)
      
 
  usingMethod = 1 #so that Lesther does not need to add an extra arg to the function
  bot2 = wavn.gWavn.teamByName[robot1]

  bestMatches = findCommonLandmark(bot1,bot2,usingMethod,skipFlag=True)
  
  #print("CommonlandmarkPano: BESTMATCHES(out of loop):", len(bestMatches))
  bestRMatches=[]
  for item in bestMatches:
      rdMatch=[item[3][1],item[3][0]]
      bestRMatches.append( [item[0], item[2], item[1],rdMatch] )
  #clDict[botName].append(bestMatches)#add SORTED bestMatches to Global Dict; trying w/ bestMatches
  #print("gClDict keys:", gClDict.keys(), "gClDict:", gClDict)common

  # common landmark is symmetric
  setCLDict(robot1,robot2,bestRMatches)
  setCLDict(robot2,robot1,bestMatches)
  #print('UPDATING robot1:', robot1, 'robot2:', robot2,' with landmarks')
  #print("UPDATING gClDict:", gClDict)#testrun to check if clDict is properly functioning
  
  return (len(bestMatches) > 0) # condition that landmark was found
  
 

    
    
    
    
    
    
    
    
    
    
    
    
    



