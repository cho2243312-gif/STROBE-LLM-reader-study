suppressPackageStartupMessages({library(lme4);library(lmerTest);library(pbkrtest);library(jsonlite)})
script_arg<-grep('^--file=',commandArgs(),value=TRUE)
src <- file.path(dirname(dirname(normalizePath(sub('^--file=', '', script_arg[1])))), 'results')
out <- file.path(src, 'mixed_effects')
dir.create(out,recursive=TRUE,showWarnings=FALSE)
set.seed(20261118)
R <- read.csv(file.path(src,'phase3_readers.csv'),na.strings=NULL)
T <- read.csv(file.path(src,'reader_times.csv'))
stopifnot(nrow(R)==13600,all(table(R$paper,R$reader)==34),!anyDuplicated(R[c('paper','item','reader')]),all(R$correct==as.integer(R$response==R$ref)))
A <- aggregate(correct~paper+reader+mode+period+journal,R,mean)
stopifnot(nrow(A)==400,nrow(T)==400,all(table(A$paper,A$mode)==2),length(unique(A$reader))==4)
for (nm in c('R','A','T')) {
 d<-get(nm);d$assisted<-as.numeric(d$mode=='AI-assisted')-.5
 for(v in c('reader','paper','period','journal'))d[[v]]<-factor(d[[v]])
 assign(nm,d)
}
write.csv(A,file.path(out,'reader_manuscript_accuracy.csv'),row.names=FALSE)
diagfit <- function(f) list(formula=paste(deparse(formula(f)),collapse=' '),singular=isSingular(f,tol=1e-4),optimizer=f@optinfo$optimizer,opt_code=f@optinfo$conv$opt,messages=f@optinfo$conv$lme4$messages,variance=as.data.frame(VarCorr(f)),fixed=fixef(f),logLik=as.numeric(logLik(f)))
forms <- list(accuracy_RI=correct~assisted+period+journal+(1|reader)+(1|paper),accuracy_RS=correct~assisted+period+journal+(1+assisted||reader)+(1+assisted||paper),time_RI=time_min~assisted+period+journal+(1|reader)+(1|paper),time_RS=time_min~assisted+period+journal+(1+assisted||reader)+(1+assisted||paper))
fits<-list();diagnostics<-list();res<-list()
for(nm in names(forms)) {
 cat('Fitting',nm,'\n');flush.console()
 d<-if(startsWith(nm,'accuracy'))A else T
 f<-lmer(forms[[nm]],data=d,REML=TRUE,control=lmerControl(optimizer='bobyqa',optCtrl=list(maxfun=200000)))
 fits[[nm]]<-f;diagnostics[[nm]]<-diagfit(f)
 s<-summary(f,ddf='Kenward-Roger')$coefficients['assisted',]
 ci<-s['Estimate']+c(-1,1)*qt(.975,s['df'])*s['Std. Error']
 res[[nm]]<-data.frame(model=nm,estimate=s['Estimate'],se=s['Std. Error'],df=s['df'],ci_low=ci[1],ci_high=ci[2],p_two_sided=s['Pr(>|t|)'],p_NI=if(startsWith(nm,'accuracy'))pt((s['Estimate']+.02)/s['Std. Error'],s['df'],lower.tail=FALSE) else NA,singular=isSingular(f))
 print(res[[nm]]);flush.console()
}
write.csv(do.call(rbind,res),file.path(out,'mixed_model_contrasts.csv'),row.names=FALSE)
saveRDS(fits,file.path(out,'linear_models.rds'))
write_json(diagnostics,file.path(out,'final_diagnostics.json'),pretty=TRUE,auto_unbox=TRUE,digits=NA)
for(nm in c('accuracy_RS','time_RS')) {
 cat('Bootstrapping',nm,'2000 simulations\n');flush.console()
 cache<-file.path(out,paste0(nm,'_bootstrap.rds'))
 b<-bootMer(fits[[nm]],FUN=function(f)c(effect=unname(fixef(f)['assisted']),singular=as.numeric(isSingular(f))),nsim=2000,seed=20261118,use.u=FALSE,type='parametric',parallel=if (.Platform$OS.type=='windows') 'no' else 'multicore',ncpus=4)
 saveRDS(b,file.path(out,paste0(nm,'_bootstrap.rds')))
 write.csv(as.data.frame(b$t),file.path(out,paste0(nm,'_bootstrap.csv')),row.names=FALSE)
 z<-list(ci=quantile(b$t[,1],c(.025,.975),na.rm=TRUE),successful=sum(is.finite(b$t[,1])),singular_fraction=mean(b$t[,2],na.rm=TRUE),failures=attr(b,'bootFail'),messages=capture.output(print(attr(b,'boot.all.msgs'))))
 write_json(z,file.path(out,paste0(nm,'_bootstrap_summary.json')),pretty=TRUE,auto_unbox=TRUE,digits=NA)
 print(z);flush.console()
}
cat('Fitting item-level GLMM\n');flush.console()
g<-glmer(correct~assisted+period+journal+(1|item)+(1|paper)+(1|paper:item)+(1+assisted||reader),data=R,family=binomial(),nAGQ=1,control=glmerControl(optimizer='bobyqa',optCtrl=list(maxfun=200000)))
saveRDS(g,file.path(out,'logistic_item_random_model.rds'))
diagnostics$accuracy_GLMM<-diagfit(g)
s<-coef(summary(g))['assisted',];ci<-s[1]+c(-1,1)*qnorm(.975)*s[2]
write.csv(data.frame(log_OR=s[1],se=s[2],OR=exp(s[1]),ci_low=exp(ci[1]),ci_high=exp(ci[2]),p_two_sided=s[4],singular=isSingular(g)),file.path(out,'logistic_item_random_contrast.csv'),row.names=FALSE)
write_json(diagnostics,file.path(out,'final_diagnostics.json'),pretty=TRUE,auto_unbox=TRUE,digits=NA)
capture.output(sessionInfo(),file=file.path(out,'session_info.txt'))
cat('Completed\n')
