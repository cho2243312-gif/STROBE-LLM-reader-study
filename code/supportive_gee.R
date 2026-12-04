args<-commandArgs(trailingOnly=TRUE); out<-if(length(args))args[1] else 'results'
fitgee<-function(form,data,fam='binomial',independent=FALSE) {
 mf<-model.frame(form,data); X<-model.matrix(form,mf); y<-model.response(mf); g<-split(seq_along(y),data$paper); n<-length(y); p<-ncol(X)
 init<-glm.fit(X,y,family=if(fam=='binomial')binomial() else gaussian()); beta<-coef(init); alpha<-0
 rinv<-function(M,a) {(M-a/(1+(nrow(M)-1)*a)*matrix(colSums(M),nrow(M),ncol(M),byrow=TRUE))/(1-a)}
 eq<-function(b,a) {
 mu<-if(fam=='binomial')plogis(drop(X%*%b)) else drop(X%*%b); v<-if(fam=='binomial')pmax(mu*(1-mu),1e-9) else rep(1,n); pear<-(y-mu)/sqrt(v)
 H<-matrix(0,p,p);U<-numeric(p);scores<-matrix(0,length(g),p);j<-0
 for(ii in g) {j<-j+1;Di<-X[ii,,drop=FALSE]*sqrt(v[ii]);ri<-matrix(pear[ii],ncol=1);ui<-drop(crossprod(Di,rinv(ri,a)));H<-H+crossprod(Di,rinv(Di,a));U<-U+ui;scores[j,]<-ui}
 list(H=H,U=U,scores=scores,pear=pear)
 }
 converged<-FALSE
 for(it in 1:100) {
 e<-eq(beta,alpha);newbeta<-beta+drop(solve(e$H,e$U));en<-eq(newbeta,alpha)
 phi<-sum(en$pear^2)/(n-p);num<-0;den<-0
 for(ii in g){z<-en$pear[ii];num<-num+sum(z)^2-sum(z^2);den<-den+length(ii)*(length(ii)-1)}
 newalpha<-if(independent)0 else max(-.99/(max(lengths(g))-1),min(.95,num/den/phi))
 if(max(abs(newbeta-beta))<1e-9 && abs(newalpha-alpha)<1e-9){beta<-newbeta;alpha<-newalpha;converged<-TRUE;break}
 beta<-newbeta;alpha<-newalpha
 }
 e<-eq(beta,alpha);Hi<-solve(e$H);cov<-Hi%*%crossprod(e$scores)%*%Hi;se<-sqrt(diag(cov));z<-beta/se
 list(beta=beta,se=se,alpha=alpha,converged=converged,iterations=it,result=data.frame(term=colnames(X),coefficient=beta,se=se,ci_low=beta-qnorm(.975)*se,ci_high=beta+qnorm(.975)*se,p_value=2*pnorm(-abs(z)),row.names=NULL))
}
R<-read.csv(file.path(out,'phase3_readers.csv'),check.names=FALSE);R$mode<-relevel(factor(R$mode),'Standalone');R$reader<-factor(R$reader);R$period<-factor(R$period);R$journal<-factor(R$journal)
T<-read.csv(file.path(out,'reader_times.csv'));T$mode<-relevel(factor(T$mode),'Standalone');T$reader<-factor(T$reader);T$period<-factor(T$period);T$journal<-factor(T$journal)
P<-read.csv(file.path(out,'phase3_pairs.csv'));P$entropy01<-P$entropy/.1;P$within01<-P$within_entropy/.1;P$between01<-P$between_entropy/.1
models<-list(accuracy=list(correct~mode+reader+period+journal,R,'binomial'),time=list(time_min~mode+reader+period+journal,T,'gaussian'),error_entropy=list(error~entropy01,P,'binomial'),error_within_between=list(error~within01+between01,P,'binomial'))
results<-list();validation<-list()
for(nm in names(models)){
 m<-models[[nm]];f<-fitgee(m[[1]],m[[2]],m[[3]]);f0<-fitgee(m[[1]],m[[2]],m[[3]],TRUE);base<-glm(m[[1]],data=m[[2]],family=if(m[[3]]=='binomial')binomial() else gaussian());diff<-max(abs(f0$beta-coef(base)));stopifnot(diff<1e-6,f$converged)
 a<-f$result;a$model<-nm;a$working_alpha<-f$alpha;a$converged<-f$converged;a$iterations<-f$iterations
 if(m[[3]]=='binomial'){a$odds_ratio<-exp(a$coefficient);a$or_low<-exp(a$ci_low);a$or_high<-exp(a$ci_high)}else{a$odds_ratio<-NA;a$or_low<-NA;a$or_high<-NA}
 results[[nm]]<-a;validation[[nm]]<-list(independence_vs_base_glm_max_abs_difference=diff,converged=f$converged,iterations=f$iterations,alpha=f$alpha)
}
write.csv(do.call(rbind,results),file.path(out,'supportive_gee.csv'),row.names=FALSE)
jsonlite::write_json(list(R_version=R.version.string,implementation='custom exchangeable GEE; manuscript clustered robust sandwich; asymptotic normal CIs; base glm independence validation; not geepack',checks=validation),file.path(out,'gee_validation.json'),pretty=TRUE,auto_unbox=TRUE)
print(do.call(rbind,results)[grep('mode|entropy|within|between',do.call(rbind,results)$term),])
